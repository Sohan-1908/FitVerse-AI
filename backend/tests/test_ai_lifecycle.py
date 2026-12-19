"""The garment analysis (local vision-language model, faked here), accessory recommendations from
the accessory catalogue, keeping one look (deleting the others), and the 12-hour cleanup of
temporary files, run at chosen times."""

import math
import os
from datetime import timedelta

import numpy as np
import pytest
from sqlmodel import Session, select

from app import tryon
from app.ai import accessories as ai_accessories
from app.ai import garment_attributes as ga
from app.ai import local_model
from app.config import get_settings
from app.db import get_engine
from app.garments import accessories as catalogue
from app.models import SavedLook, TryOn, User
from app.tryon import cleanup, recognise, stylist

from tests.test_tryons import FakeModel, approved_avatar, fakes, post  # noqa: F401  (fixture)

CUTOUT = np.full((64, 48, 4), (30, 40, 90, 255), np.uint8)


# ---------- garment analysis ----------

def test_the_form_only_allows_listed_values():
    s = ga.schema()
    assert set(s["required"]) == set(ga.FIELDS)
    for k, v in ga.CHOICES.items():
        assert s["properties"][k]["enum"] == v and "unknown" not in v
    assert s["properties"]["occasions"]["items"]["enum"] == ga.OCCASIONS


def tok(t, p, alts=()):
    return (t, math.log(p), [(a, math.log(q)) for a, q in alts])


def test_probabilities_are_renormalised_over_the_allowed_values():
    # The model's own distribution (before the grammar) put 0.6 on "I", which the form doesn't allow:
    # among the allowed starts ("t" of t-shirt / tank top: 0.3, "polo": 0.1) "t" has 0.75; then
    # "-shirt" 0.9 against "-sh" 0.05 (both still spell t-shirt) and "x" (nothing): 0.9 / 0.95.
    toks = [tok('{"', 1), tok("category", 1), tok('":', 1), tok(' "', 1),
            tok("t", 0.3, [("t", 0.3), ("polo", 0.1), ("I", 0.6)]),
            tok("-shirt", 0.9, [("-shirt", 0.9), ("-sh", 0.05), ("x", 0.05)]),
            tok('",', 1), tok(' "occasions": ["', 1),
            tok("work", 0.5, [("work", 0.5), ("wedding", 0.3), ("zzz", 0.2)]), tok('"]}', 1)]
    p = ga.probabilities(toks)
    assert p["category"] == pytest.approx(0.75 * 0.9 / 0.95, abs=0.002)
    assert p["occasions"] == pytest.approx(0.5 / 0.8, abs=0.002)


def test_unsure_and_contradicting_answers_are_unknown():
    raw = {"category": "t-shirt", "primary_colour": "navy", "secondary_colour": "none", "sleeves": "short_sleeve",
           "length": "shorts", "collar": "crew_neck", "pattern": "plaid!", "fabric": "cotton_jersey", "fit": "regular",
           "style": "casual", "formality": "casual", "occasions": ["casual", "moon"]}
    out = ga.consistent(ga.tidy(raw, {"category": 0.99, "primary_colour": 0.42, "length": 0.94}))
    assert out["category"] == "t-shirt" and out["confidence"]["category"] == 0.99
    assert out["primary_colour"] == "unknown"  # under SURE
    assert out["pattern"] == "unknown"  # not one of the form's values
    assert out["secondary_colour"] is None and out["occasions"] == ["casual"]
    assert out["length"] == "unknown" and out["contradicted"] == ["length"]  # a t-shirt isn't "shorts"


@pytest.fixture()
def fake_vlm(monkeypatch, tmp_path):
    calls = {"n": 0, "answer": None, "fail": False}
    monkeypatch.setattr(local_model, "available", lambda: True)
    monkeypatch.setattr(local_model, "name", lambda: "fake-vlm")

    def chat_json(messages, schema, **kw):
        calls["n"] += 1
        if calls["fail"]:
            raise local_model.LocalModelError("server crashed")
        return calls["answer"](schema), {"start_s": 0.0, "answer_s": 0.1, "tokens": 10, "tokens_lp": []}

    monkeypatch.setattr(local_model, "chat_json", chat_json)
    return calls


def test_describe_uses_the_model_caches_and_falls_back(client, fake_vlm):
    fake_vlm["answer"] = lambda s: {"category": "polo shirt", "primary_colour": "navy", "secondary_colour": "none",
                                    "sleeves": "short_sleeve", "length": "hip_length", "collar": "polo_collar",
                                    "pattern": "solid", "fabric": "cotton_jersey", "fit": "regular", "style": "casual",
                                    "formality": "casual", "occasions": ["casual"]}
    fallback = ga.from_recognition("polo shirt", 0.9, "navy", None, "short", "plain", "casual")
    a = ga.describe(CUTOUT, fallback)
    assert a["source"] == "fake-vlm" and a["category"] == "polo shirt" and a["agrees"]["category"] is True
    assert ga.describe(CUTOUT, fallback)["category"] == "polo shirt" and fake_vlm["n"] == 1  # cached
    fake_vlm["fail"] = True
    other = CUTOUT.copy()
    other[0, 0] = (1, 2, 3, 255)
    b = ga.describe(other, fallback)
    assert b["source"] == "fashion-siglip" and "server crashed" in b["note"] and b["category"] == "polo shirt"


# ---------- accessories ----------

def test_the_stylists_accessories_are_catalogue_items():
    ids = {a.id for a in catalogue.catalogue()}
    for group in stylist.EXTRAS.values():
        assert set(group) <= ids
    assert stylist.CUFFLINKS in ids
    # what the avatar can wear: the belt of the user's own Avaturn outfit, and those FitVerse models
    assert [a.id for a in catalogue.catalogue() if a.asset == catalogue.BELT_ASSET] == ["leather-belt"]
    assert {a.asset for a in catalogue.catalogue() if a.asset} == {catalogue.BELT_ASSET, catalogue.MODELLED}


def attrs(**kw):
    base = {"category": "shirt", "primary_colour": "maroon", "secondary_colour": None, "pattern": "solid",
            "style": "formal", "formality": "formal", "occasions": ["work", "dinner"]}
    return {**base, **kw}


def test_rule_picks_without_the_model_are_catalogue_items(monkeypatch):
    monkeypatch.setattr(local_model, "available", lambda: False)
    smart = ai_accessories.recommend(None, attrs(), "#6e1f2a")
    assert smart["source"] == "rules" and len(smart["items"]) >= 3
    for x in smart["items"]:
        a = catalogue.by_id(x["id"])
        assert a is not None and (x["category"], x["material"], x["colour"]) == (a.category, a.material, a.colour)
        assert x["reason"] and x["source"] == "rules"
    assert any(x["id"] == "leather-belt" and x["has_3d"] for x in smart["items"])
    sport = ai_accessories.recommend(None, attrs(category="track pants", style="sporty", formality="casual",
                                                 occasions=["sport"]), "#202020")
    cats = {x["category"] for x in sport["items"]}
    assert "ring" not in cats and "chain" not in cats and "necklace" not in cats  # no jewellery with track pants
    assert all("sport" in catalogue.by_id(x["id"]).styles for x in sport["items"])


def test_model_picks_are_checked(client, fake_vlm):
    def answer(schema):
        p = schema["properties"]
        out = {sl: {"id": v["properties"]["id"]["enum"][0], "reason": "It suits the maroon shirt."} for sl, v in p.items()}
        out["watch"] = {"id": "rolex-daytona", "reason": "Luxury."}  # not a candidate: the rules pick one
        out["ring"] = {"id": out["ring"]["id"], "reason": "A bargain at $20."}  # prices: replaced
        out["bracelet"] = {"id": out["bracelet"]["id"], "reason": "Picks up the emerald green of the shirt."}  # made up
        return out

    fake_vlm["answer"] = answer
    r = ai_accessories.recommend(CUTOUT, attrs(), "#6e1f2a", measured=["maroon"])
    by = {x["category"]: x for x in r["items"]}
    assert r["source"] == "fake-vlm" and all(catalogue.by_id(x["id"]) for x in r["items"])
    assert by["watch"]["source"] == "rules" and by["watch"]["id"] != "rolex-daytona"
    assert by["ring"]["source"] == "rules" and "$" not in by["ring"]["reason"]
    assert by["bracelet"]["source"] == "rules"
    assert by["belt"]["source"] == "fake-vlm" and by["belt"]["reason"] == "It suits the maroon shirt."
    assert "sunglasses" not in by  # (not recommended: they changed the face)
    # A colour the garment and the accessory don't have: the rules' reason instead.
    assert not ai_accessories.grounded("Silver suits the maroon shirt.", catalogue.by_id("gold-band-ring"),
                                       {"maroon"}, list(catalogue.catalogue()))
    n = fake_vlm["n"]
    ai_accessories.recommend(CUTOUT, attrs(), "#6e1f2a", measured=["maroon"])
    assert fake_vlm["n"] == n  # cached


def test_a_try_on_lists_its_accessories(logged_in, fakes):  # noqa: F811
    approved_avatar()
    fakes["model"] = FakeModel("dress shirt", (recognise.SLEEVES["long"],))
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "ready" and t["attributes"]["source"] == "fashion-siglip"  # (the model is off in tests)
    assert len(t["accessories"]) >= 3
    for x in t["accessories"]:
        assert catalogue.by_id(x["id"]) is not None and x["on_avatar"] is False  # (no Avaturn avatar: no belt)
    assert t["expires_at"] is not None and not t["kept"] and not t["expired"]


# ---------- keep one look ----------

def ready_tryon(client, fakes):  # noqa: F811
    approved_avatar()
    fakes["model"] = FakeModel("dress shirt", (recognise.SLEEVES["long"],))
    tid = post(client).json()["id"]
    client.get(f"/api/tryons/{tid}/looks")  # builds every look (background tasks run at once in tests)
    return tid


def folder_of(tid):
    with Session(get_engine()) as s:
        t = s.get(TryOn, tid)
        return tryon.tryon_dir(t.user_id, t.id)


def test_keep_a_look_deletes_the_other_variants(logged_in, fakes, tmp_path):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    avatar_file = tmp_path / "avatars" / "1" / "1" / "avaturn.glb"
    avatar_file.parent.mkdir(parents=True, exist_ok=True)
    avatar_file.write_bytes(b"glTF")
    logged_in.post(f"/api/tryons/{tid}/looks/1")
    earlier = logged_in.post("/api/saved", json={"tryon_id": tid}).json()  # an earlier save is kept too
    logged_in.post(f"/api/tryons/{tid}/looks/2")
    looks = logged_in.get(f"/api/tryons/{tid}/looks").json()
    assert looks["others"] >= 2
    folder = folder_of(tid)
    before = {p.name for p in folder.iterdir()}
    r = logged_in.post("/api/saved/keep", json={"tryon_id": tid})
    assert r.status_code == 200
    kept = r.json()["saved"]
    assert kept["title"] == looks["looks"][1]["title"] and kept["available"]
    after = {p.name for p in folder.iterdir()}
    assert set(r.json()["deleted"]) == before - after and r.json()["failed"] == [], (r.json(), before, after)
    with Session(get_engine()) as s:
        rows = s.exec(select(SavedLook).where(SavedLook.tryon_id == tid)).all()
        keep = {tryon.saved_file(x, e) for x in rows for e in (".glb", ".png")}
    assert {n for n in after if n.endswith((".glb", ".png"))} == keep  # only the saved looks' files
    assert "garment.webp" in after and avatar_file.exists()  # the cut-out and the avatar stay
    assert logged_in.get(f"/api/saved/{earlier['id']}/model.glb").status_code == 200
    again = logged_in.get(f"/api/tryons/{tid}/looks").json()
    assert again["others"] == 0 and again["preparing"] is False  # the others aren't rebuilt by themselves
    assert logged_in.get(f"/api/tryons/{tid}").json()["kept"] is True


def test_keep_is_only_for_your_own_try_ons(logged_in, fakes):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    logged_in.post("/api/auth/logout")
    logged_in.post("/api/auth/register", json={"email": "v@example.com", "password": "longenough1"})
    assert logged_in.post("/api/saved/keep", json={"tryon_id": tid}).status_code == 404
    assert any(folder_of(tid).iterdir())


# ---------- 12-hour cleanup ----------

def made_at(tid):
    with Session(get_engine()) as s:
        return cleanup.utc(s.get(TryOn, tid).created_at)


def test_expiry_is_set_when_a_try_on_is_made(logged_in, fakes):  # noqa: F811
    approved_avatar()
    tid = post(logged_in).json()["id"]
    with Session(get_engine()) as s:
        t = s.get(TryOn, tid)
        assert cleanup.utc(t.expires_at) - cleanup.utc(t.created_at) == timedelta(hours=12)


def test_an_unsaved_try_on_is_deleted_after_12_hours(logged_in, fakes, tmp_path):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    folder, t0 = folder_of(tid), made_at(tid)
    keep = [tmp_path / "avatars" / "1" / "1" / "avaturn.glb", tmp_path / "garments" / "tee" / "model.glb"]
    for f in keep:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"glTF")
    r = cleanup.sweep(t0 + timedelta(hours=11, minutes=59))
    assert r.deleted_tryons == [] and folder.is_dir()
    r = cleanup.sweep(t0 + timedelta(hours=12, seconds=1))
    assert r.deleted_tryons == [tid] and not folder.exists()
    with Session(get_engine()) as s:
        assert s.get(TryOn, tid) is None
    assert all(f.exists() for f in keep)  # avatars and the shared garment renders are never touched
    assert cleanup.sweep(t0 + timedelta(days=30)).deleted_tryons == []  # nothing left to do


def test_a_saved_look_keeps_its_recipe_and_is_rebuilt(logged_in, fakes):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    logged_in.post(f"/api/tryons/{tid}/looks/1")
    saved = logged_in.post("/api/saved", json={"tryon_id": tid}).json()
    folder, t0 = folder_of(tid), made_at(tid)
    later = t0 + timedelta(hours=13)
    # Rebuilt an hour ago (by the clock of the sweep): the saved look's files stay; the rest go.
    with Session(get_engine()) as s:
        row = s.get(SavedLook, saved["id"])
        mine = {tryon.saved_file(row), tryon.saved_file(row, ".png")}
    for n in mine:
        os.utime(folder / n, (later.timestamp() - 3600, later.timestamp() - 3600))
    r = cleanup.sweep(later)
    assert r.trimmed_tryons == [tid] and r.deleted_tryons == []
    assert {p.name for p in folder.iterdir()} == mine | {"garment.webp"}
    t = logged_in.get(f"/api/tryons/{tid}").json()
    assert t["expired"] and logged_in.get("/api/saved").json()[0]["available"]
    # 12 hours after that, its model and picture go too; the recipe rebuilds them.
    cleanup.sweep(later + timedelta(hours=12))
    assert {p.name for p in folder.iterdir()} == {"garment.webp"}
    gone = logged_in.get("/api/saved").json()[0]
    assert not gone["available"]
    assert logged_in.post(f"/api/saved/{saved['id']}/redress").status_code == 202
    assert logged_in.get("/api/saved").json()[0]["available"]
    assert logged_in.get(f"/api/tryons/{tid}/looks").json()["preparing"] is False  # (no rebuilding the rest)


def test_other_users_and_busy_try_ons_are_left_alone(logged_in, fakes):  # noqa: F811
    mine = ready_tryon(logged_in, fakes)
    logged_in.post("/api/auth/logout")
    logged_in.post("/api/auth/register", json={"email": "v@example.com", "password": "longenough1"})
    approved_avatar("v@example.com")
    theirs = post(logged_in).json()["id"]
    with Session(get_engine()) as s:  # theirs was made 12 hours after mine
        t = s.get(TryOn, theirs)
        t.created_at = made_at(mine) + timedelta(hours=12)
        t.expires_at = t.created_at + timedelta(hours=12)
        s.add(t)
        s.commit()
    r = cleanup.sweep(made_at(mine) + timedelta(hours=13))
    assert r.deleted_tryons == [mine] and folder_of(theirs).is_dir()
    with Session(get_engine()) as s:
        t = s.get(TryOn, theirs)
        t.status = "processing"
        s.add(t)
        s.commit()
    r = cleanup.sweep(made_at(theirs) + timedelta(hours=13))
    assert r.skipped == [theirs] and folder_of(theirs).is_dir()


def test_a_failed_deletion_is_retried(logged_in, fakes, monkeypatch):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    t0 = made_at(tid)
    real = cleanup.shutil.rmtree

    def locked(p, *a, **kw):
        raise PermissionError("file in use")

    monkeypatch.setattr(cleanup.shutil, "rmtree", locked)
    r = cleanup.sweep(t0 + timedelta(hours=13))
    assert r.deleted_tryons == [] and r.failed and folder_of(tid).is_dir()
    with Session(get_engine()) as s:
        assert s.get(TryOn, tid) is not None  # the row stays, so the next sweep finds it
    monkeypatch.setattr(cleanup.shutil, "rmtree", real)
    assert cleanup.sweep(t0 + timedelta(hours=13, minutes=10)).deleted_tryons == [tid]


def test_left_over_folders_and_old_caches_go(client, tmp_path):
    now = cleanup.utc(cleanup.datetime.now(cleanup.timezone.utc))
    stray, fresh = tmp_path / "tryons" / "7" / "99", tmp_path / "tryons" / "7" / "100"
    stray.mkdir(parents=True)
    fresh.mkdir(parents=True)
    (stray / "look-abc.glb").write_bytes(b"glTF")
    old = (now - timedelta(hours=13)).timestamp()
    os.utime(stray, (old, old))
    cache = tmp_path / "cache" / "garment-attributes"
    cache.mkdir(parents=True)
    (cache / "a.json").write_text("{}")
    (cache / "b.json").write_text("{}")
    os.utime(cache / "a.json", (old, old))
    cleanup.sweep(now)
    assert not stray.exists() and fresh.exists()
    assert not (cache / "a.json").exists() and (cache / "b.json").exists()


def test_try_ons_made_before_expiry_get_12_hours_from_now(logged_in, fakes):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    with Session(get_engine()) as s:
        t = s.get(TryOn, tid)
        t.created_at, t.expires_at = t.created_at - timedelta(days=4), None
        s.add(t)
        s.commit()
    now = made_at(tid) + timedelta(days=4)
    assert cleanup.date_old_rows(now) == 1
    assert cleanup.sweep(now + timedelta(hours=11)).deleted_tryons == []
    assert cleanup.sweep(now + timedelta(hours=12)).deleted_tryons == [tid]
