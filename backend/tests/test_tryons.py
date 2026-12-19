"""Try-on: photo → recognised kind and colour → avatar rebuilt wearing the matched garment.

The real image model (800 MB) and Blender are replaced by fakes; the photo handling, GrabCut cut-out,
colours, garment choice, outfit and privacy rules run for real."""

import io
import json
import struct

import cv2
import numpy as np
import pytest
from PIL import Image
from sqlmodel import Session, select

from app import tryon
from app.tryon import stylist
from app.avatar import makehuman
from app.config import get_settings
from app.db import get_engine
from app.models import Avatar, User
from app.tryon import fashion, recognise


class FakeModel:
    """Every text gets its own axis; every photo 'looks like' the text `target` (and `also`, such
    as a sleeve description)."""

    def __init__(self, target: str, also: tuple[str, ...] = ()):
        self.targets = [f"a photo of a {target}", *also]
        self.axes: dict[str, int] = {}

    def _axis(self, text):
        return self.axes.setdefault(text, len(self.axes))

    def embed_texts(self, texts):
        out = np.zeros((len(texts), 128), np.float32)
        for i, t in enumerate(texts):
            out[i, self._axis(t)] = 1
        return out

    def embed_image(self, rgb):
        v = np.zeros(128, np.float32)
        for t in self.targets:
            v[self._axis(t)] = 1
        return v / np.linalg.norm(v)


def garment_photo(colour=(200, 30, 40), stripes=False, size=(480, 640)) -> np.ndarray:
    """A 'garment' (a coloured block) on a cluttered grey shop background."""
    w, h = size
    rng = np.random.default_rng(1)
    img = (rng.normal(150, 12, (h, w, 3))).clip(0, 255).astype(np.uint8)
    img[h // 5 : h * 4 // 5, w // 4 : w * 3 // 4] = colour
    if stripes:
        for y in range(h // 5, h * 4 // 5, 24):
            img[y : y + 12, w // 4 : w * 3 // 4] = (240, 240, 240)
    return img


def jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=92)
    return buf.getvalue()


# ---------- recognition (no server) ----------

def test_cutout_finds_the_garment_and_its_colour():
    rgb = garment_photo()
    small, fg, _ = recognise.cutout(rgb, (0.1, 0.1, 0.9, 0.9))
    h, w = fg.shape
    inside = fg[h // 5 + 5 : h * 4 // 5 - 5, w // 4 + 5 : w * 3 // 4 - 5].mean()
    outside = fg[: h // 6].mean()
    assert inside > 0.95 and outside < 0.05
    crop, m = recognise._crop(small, fg)
    hexc, palette, pattern = recognise.colours(crop, m)
    r, g, b = (int(hexc[i : i + 2], 16) for i in (1, 3, 5))
    assert r > 170 and g < 80 and b < 80 and pattern == "plain"


def test_stripes_are_patterned():
    rgb = garment_photo(colour=(20, 40, 160), stripes=True)
    small, fg, _ = recognise.cutout(rgb, (0.1, 0.1, 0.9, 0.9))
    crop, m = recognise._crop(small, fg)
    assert recognise.colours(crop, m)[2] == "patterned"


def test_recognise_maps_labels_to_kinds():
    r = recognise.recognise(FakeModel("hoodie"), garment_photo())
    assert (r.label, r.kind) == ("hoodie", "sweater") and r.confidence > 0.9
    assert r.cutout is not None and r.cutout.shape[2] == 4
    assert recognise.recognise(FakeModel("handbag"), garment_photo()).kind is None


def test_sleeves_pick_the_right_top():
    long_sleeves = recognise.SLEEVES["long"]
    r = recognise.recognise(FakeModel("polo shirt", (long_sleeves,)), garment_photo())
    assert (r.label, r.kind, r.sleeves) == ("button-up shirt", "shirt", "long")
    r = recognise.recognise(FakeModel("t-shirt", (long_sleeves,)), garment_photo())
    assert (r.kind, r.label) == ("long-sleeve tee", "long-sleeved t-shirt")
    r = recognise.recognise(FakeModel("dress shirt", (recognise.SLEEVES["short"],)), garment_photo())
    assert r.kind == "polo"
    r = recognise.recognise(FakeModel("dress shirt"), garment_photo())  # sleeves unclear: keep the label
    assert (r.kind, r.sleeves) == ("shirt", None)
    assert recognise.recognise(FakeModel("skirt", (long_sleeves,)), garment_photo()).sleeves is None


def trousers_photo(legs: int, colour=(60, 62, 50), size=(480, 640), cuffs: bool = False) -> np.ndarray:
    """A pair of 'trousers' laid flat: a waist-to-crotch block (80 px of rise) and two legs `legs`
    px long with a gap between them, on the cluttered shop background. cuffs: the legs' last 8%
    gathered in to half their width."""
    w, h = size
    rng = np.random.default_rng(1)
    img = (rng.normal(150, 12, (h, w, 3))).clip(0, 255).astype(np.uint8)
    top, cx = 140, w // 2
    img[top : top + 80, cx - 100 : cx + 100] = colour
    img[top + 80 : top + 80 + legs, cx - 100 : cx - 20] = colour
    img[top + 80 : top + 80 + legs, cx + 20 : cx + 100] = colour
    if cuffs:
        y = top + 80 + int(legs * 0.92)
        img[y : top + 80 + legs, cx - 100 : cx - 80] = img[y : top + 80 + legs, cx - 40 : cx - 20] = 150
        img[y : top + 80 + legs, cx + 20 : cx + 40] = img[y : top + 80 + legs, cx + 80 : cx + 100] = 150
    return img


def test_leg_length_is_read_from_the_legs():
    # (the model alone took a cargo cut off at mid-calf for full length: the legs against the rise say)
    full = recognise.recognise(FakeModel("trousers"), trousers_photo(330), (0.1, 0.1, 0.9, 0.95))
    assert (full.kind, full.length) == ("trousers", "full") and full.legs_ratio > 2.1
    cropped = recognise.recognise(FakeModel("trousers"), trousers_photo(150), (0.1, 0.1, 0.9, 0.9))
    assert (cropped.kind, cropped.length) == ("trousers", "three-quarter")
    short = recognise.recognise(FakeModel("trousers"), trousers_photo(50), (0.1, 0.1, 0.9, 0.9))
    assert (short.kind, short.label, short.length) == ("shorts", "shorts", "shorts")
    long_shorts = recognise.recognise(FakeModel("shorts"), trousers_photo(330), (0.1, 0.1, 0.9, 0.95))
    assert long_shorts.kind == "trousers"
    assert recognise.recognise(FakeModel("t-shirt"), garment_photo()).length is None  # tops have none


def test_gathered_ankles_and_prints_are_read():
    gathered = recognise.CUFFS["gathered"][0]
    r = recognise.recognise(FakeModel("trousers", (gathered,)), trousers_photo(330, cuffs=True), (0.1, 0.1, 0.9, 0.95))
    assert r.hems == "gathered"
    # (legs as wide at the hem as above aren't gathered, whatever the model says)
    r = recognise.recognise(FakeModel("trousers", (gathered,)), trousers_photo(330), (0.1, 0.1, 0.9, 0.95))
    assert r.hems == "open"
    assert recognise.recognise(FakeModel("trousers"), trousers_photo(50), (0.1, 0.1, 0.9, 0.9)).hems is None  # shorts
    # A print that is shades of one colour (camouflage) passes for plain by hue: the model says.
    camo = recognise.PRINTS["print"][0]
    r = recognise.recognise(FakeModel("trousers", (camo,)), trousers_photo(330), (0.1, 0.1, 0.9, 0.95))
    assert r.pattern == "patterned" and r.swatch is not None and r.swatch.shape == (256, 256, 3)
    assert 0.1 < r.swatch_m < 2.0
    plain = recognise.recognise(FakeModel("trousers"), trousers_photo(330), (0.1, 0.1, 0.9, 0.95))
    assert plain.pattern == "plain" and plain.swatch is None


def test_swatch_tiles_seamlessly():
    rng = np.random.default_rng(3)
    blobs = cv2.GaussianBlur(rng.integers(0, 255, (300, 300, 3)).astype(np.uint8), (0, 0), 6)
    sw = recognise.swatch(blobs, np.ones((300, 300), bool))
    assert sw is not None
    f = sw.astype(float)
    inner = np.abs(np.diff(f, axis=1)).mean()  # (neighbouring columns differ this much)
    assert np.abs(f[:, 0] - f[:, -1]).mean() < 3 * inner and np.abs(f[0] - f[-1]).mean() < 3 * inner


def test_leg_length_goes_to_the_avaturn_bottom():
    cargo = tryon.item("avaturn-3028-bottom")
    worn = tryon.outfit(cargo, "male", "#4f5047", own_clothes=True, length="full")
    assert [g.get("length") for g in worn if g["slot"] == "bottom"] == ["full"]
    assert all("length" not in g for g in tryon.outfit(cargo, "male", "#4f5047", own_clothes=True))
    worn = tryon.outfit(cargo, "male", "#4f5047", "patterned", own_clothes=True, hems="gathered",
                        print_file="print.png", print_m=0.5)
    assert [(g.get("hems"), g.get("print"), g.get("print_m")) for g in worn if g["slot"] == "bottom"] == [
        ("gathered", "print.png", 0.5)]
    assert "three-quarter" in cargo.tags  # (Avaturn made it to mid-calf)


def test_every_label_and_kind_is_in_the_library():
    from app.garments import KINDS, load_catalogue

    have = {i.kind for i in load_catalogue()}
    assert set(recognise.KIND_LABELS) == set(KINDS) <= have
    assert {k for k in recognise.LABELS.values() if k} <= have


def test_outfit_composition(monkeypatch):
    monkeypatch.setattr(get_settings(), "cloth_drape", True)
    items = {i.id: i for i in tryon.library.load_catalogue()}
    top = tryon.outfit(items["red-rib-sweater"], "female", "#112233")
    assert {g["slot"]: g.get("colour_hex") for g in top} == {"top": "#112233", "bottom": None, "shoes": None}
    dress = tryon.outfit(items["black-shift-dress"], "female", "#445566")
    assert sorted(g["slot"] for g in dress) == ["dress", "shoes"]
    # A printed 3D garment is smoothed when the photo was plain; a knit keeps its texture.
    assert tryon.outfit(items["striped-button-shirt"], "male", "#4a181b", "plain")[0]["flatten"] is True
    assert tryon.outfit(items["striped-button-shirt"], "male", "#4a181b", "patterned")[0]["flatten"] is False
    assert tryon.outfit(items["red-rib-sweater"], "male", "#4a181b", "plain")[0]["flatten"] is False
    own = tryon.outfit(items["red-rib-sweater"], "female", "#112233", own_clothes=True)
    assert [g["slot"] for g in own] == ["top"]  # an Avaturn avatar keeps its own bottom and shoes
    shoes = tryon.outfit(items["brown-ankle-boots"], "male", None)
    assert [g["asset"] for g in shoes if g["slot"] == "shoes"] == [items["brown-ankle-boots"].asset]
    assert all("colour_hex" not in g for g in shoes)
    # A collared shirt (its catalogue cut says so) gets a standing collar made; a crew-neck tee doesn't.
    assert tryon.outfit(items["striped-button-shirt"], "male", "#4a181b", own_clothes=True)[0].get("collar") is True
    assert tryon.outfit(items["blue-long-sleeve-tee"], "male", "#4a181b", own_clothes=True)[0]["collar"] is False
    # Loose garments are draped with a cloth simulation; trousers and shoes stay as fitted.
    assert {g["slot"]: g.get("drape", False) for g in top} == {"top": True, "bottom": False, "shoes": False}
    assert {g["slot"]: g.get("drape", False) for g in dress} == {"dress": True, "shoes": False}
    monkeypatch.setattr(get_settings(), "cloth_drape", False)  # off by default
    assert not any(g.get("drape") for g in tryon.outfit(items["red-rib-sweater"], "female", "#112233"))


# ---------- API ----------

def recorded_glb(ids) -> bytes:
    """A GLB as the Blender build writes one for an avatar wearing accessories: their ids in the
    scene's extras (b"glTF" stands for a model wearing none)."""
    ids = sorted(ids)
    if not ids:
        return b"glTF"
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [], "extras": {"fitverse_accessories": ",".join(ids)}}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


@pytest.fixture()
def fakes(monkeypatch):
    """Fake image model and Blender; returns the jobs Blender was given."""
    state = {"model": FakeModel("polo shirt"), "builds": []}
    monkeypatch.setattr(fashion, "available", lambda: True)
    monkeypatch.setattr(fashion, "get_model", lambda: state["model"])

    def build(out, **kw):
        state["builds"].append(kw)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(recorded_glb(a["id"] for a in kw.get("accessories") or []))
        if kw.get("thumb"):
            kw["thumb"].write_bytes(b"PNG")
        return {"ok": True}

    monkeypatch.setattr(makehuman, "build", build)
    return state


def approved_avatar(email="u@example.com", body="male"):
    with Session(get_engine()) as s:
        user = s.exec(select(User).where(User.email == email)).one()
        av = Avatar(user_id=user.id, status="approved", pipeline="makehuman", height_cm=178, body_type=body,
                    is_active=True, shape_params={"makehuman": {"weight_macro": 0.5, "height_macro": 0.5,
                                                                 "targets": {}}, "skin_tone": "#a07050"})
        s.add(av)
        s.commit()
        return av.id


def post(client, rgb=None, box="0.1,0.1,0.9,0.9"):
    data = jpeg(garment_photo() if rgb is None else rgb)
    return client.post("/api/tryons", files={"photo": ("g.jpg", data, "image/jpeg")}, data={"box": box})


def test_needs_login(client):
    assert client.get("/api/tryons").status_code == 401
    assert client.get("/api/tryons/kinds").status_code == 401


def test_kinds(logged_in):
    kinds = logged_in.get("/api/tryons/kinds").json()["kinds"]
    assert {k["kind"] for k in kinds} == set(recognise.KIND_LABELS)


def test_needs_an_approved_avatar_and_a_real_photo(logged_in, fakes):
    assert post(logged_in).status_code == 409
    approved_avatar()
    bad = logged_in.post("/api/tryons", files={"photo": ("g.jpg", b"not an image", "image/jpeg")})
    assert bad.status_code == 422
    assert post(logged_in, box="0.9,0.1,0.1,0.9").status_code == 422
    assert post(logged_in, box="a,b,c,d").status_code == 422


def test_full_flow(logged_in, fakes, tmp_path):
    approved_avatar()
    r = post(logged_in)
    assert r.status_code == 202
    t = logged_in.get(f"/api/tryons/{r.json()['id']}").json()  # background job has run
    assert t["status"] == "ready", t
    assert (t["label"], t["kind"], t["kind_label"]) == ("polo shirt", "polo", "Polo / short-sleeve shirt")
    assert t["garment_name"] == "Henley polo" and t["pattern"] == "plain"  # dyed: not "Grey henley polo"
    assert int(t["colour_hex"][1:3], 16) > 170  # red
    folder = tmp_path / "tryons" / "1" / str(t["id"])
    assert not (folder / "photo.jpg").exists()  # privacy: the store photo is gone
    assert (folder / "garment.webp").exists()
    assert logged_in.get(t["model_url"]).content == b"glTF"
    assert logged_in.get(t["photo_url"]).headers["content-type"] == "image/webp"
    job = fakes["builds"][-1]
    assert job["fit"]["weight_macro"] == 0.5 and job["gender"] == "male"
    worn = {g["slot"]: g for g in job["garments"]}
    assert set(worn) == {"top", "bottom", "shoes"} and worn["top"]["colour_hex"] == t["colour_hex"]
    assert [x["id"] for x in logged_in.get("/api/tryons").json()] == [t["id"]]


def test_worn_name_drops_the_library_colour_and_print():
    from app.routers.tryons import worn_name

    items = {i.id: i for i in tryon.library.load_catalogue()}
    assert worn_name(items["grey-henley-polo"], True, "plain") == "Henley polo"
    assert worn_name(items["grey-henley-polo"], False, None) == "Grey henley polo"
    assert worn_name(items["striped-button-shirt"], True, "plain") == "Button-up shirt"
    assert worn_name(items["striped-button-shirt"], True, "patterned") == "Striped button-up shirt"
    assert worn_name(items["denim-shorts"], True, "plain") == "Denim shorts"  # denim is the cloth, not a print


def test_long_sleeved_shirt_is_worn_as_a_shirt(logged_in, fakes):
    """The bug report: a long-sleeved button-up shirt was put on the avatar as a short-sleeved polo."""
    approved_avatar()
    fakes["model"] = FakeModel("dress shirt", (recognise.SLEEVES["long"],))
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "ready" and t["kind"] == "shirt" and t["garment_name"] == "Button-up shirt"
    top = next(g for g in fakes["builds"][-1]["garments"] if g["slot"] == "top")
    assert top["asset"] == "male_casualsuit03:top" and top["flatten"] is True


def test_unsupported_garment_then_user_picks_the_kind(logged_in, fakes, tmp_path):
    approved_avatar()
    fakes["model"] = FakeModel("jacket")
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "failed" and "jacket" in t["error"] and t["model_url"] is None
    assert not fakes["builds"]
    assert not (tmp_path / "tryons" / "1" / str(t["id"]) / "photo.jpg").exists()
    assert t["photo_url"]  # the cut-out is kept so the user can pick the type

    assert logged_in.post(f"/api/tryons/{t['id']}/kind", json={"kind": "spacesuit"}).status_code == 422
    r = logged_in.post(f"/api/tryons/{t['id']}/kind", json={"kind": "sweater"})
    assert r.status_code == 202
    t = logged_in.get(f"/api/tryons/{t['id']}").json()
    assert t["status"] == "ready" and t["kind"] == "sweater" and t["kind_from_user"]
    assert t["label"] == "jacket"  # what it looked like stays
    worn = {g["slot"]: g for g in fakes["builds"][-1]["garments"]}
    assert worn["top"]["asset"] and "colour_hex" in worn["top"]


def test_failed_build_is_reported(logged_in, fakes, monkeypatch):
    approved_avatar()

    def broken(out, **kw):
        raise makehuman.MakeHumanError("blender crashed")

    monkeypatch.setattr(makehuman, "build", broken)
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "failed" and "try again" in t["error"]


def test_missing_model_is_reported(logged_in, fakes, monkeypatch):
    approved_avatar()
    monkeypatch.setattr(fashion, "available", lambda: False)
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "failed" and "not set up" in t["error"]


def test_private_and_deletable(logged_in, fakes, tmp_path):
    approved_avatar()
    tid = post(logged_in).json()["id"]
    folder = tmp_path / "tryons" / "1" / str(tid)
    assert folder.exists()
    logged_in.post("/api/auth/logout")
    assert logged_in.post("/api/auth/register", json={"email": "other@example.com",
                                                      "password": "longenough1"}).status_code == 201
    assert logged_in.get(f"/api/tryons/{tid}").status_code == 404
    assert logged_in.get(f"/api/tryons/{tid}/garment.webp").status_code == 404
    assert logged_in.delete(f"/api/tryons/{tid}").status_code == 404
    logged_in.post("/api/auth/logout")
    logged_in.post("/api/auth/login", json={"email": "u@example.com", "password": "longenough1"})
    assert logged_in.delete(f"/api/tryons/{tid}").status_code == 204
    assert not folder.exists()
    assert logged_in.get(f"/api/tryons/{tid}").status_code == 404


# ---------- complete the look ----------

def test_looks_are_prepared_with_pictures(logged_in, fakes):
    approved_avatar()
    fakes["model"] = FakeModel("dress shirt", (recognise.SLEEVES["long"],))
    tid = post(logged_in).json()["id"]
    # After the try-on, the looks are built in the background, each with a picture.
    assert len(fakes["builds"]) == 1 + stylist.LOOKS and all(b["thumb"] for b in fakes["builds"])
    r = logged_in.get(f"/api/tryons/{tid}/looks").json()
    assert r["wearing"] == 0 and len(r["looks"]) == stylist.LOOKS and not r["preparing"]
    assert all(lk["ready"] and lk["picture_url"] for lk in r["looks"])
    assert logged_in.get(r["basics_picture_url"]).content == b"PNG"
    assert logged_in.get(r["looks"][2]["picture_url"]).content == b"PNG"
    for b, lk in zip(fakes["builds"][1:], r["looks"]):  # each look's pieces, each in its colour
        worn = {g["slot"]: g for g in b["garments"]}
        assert worn["top"]["colour_hex"] == logged_in.get(f"/api/tryons/{tid}").json()["colour_hex"]
        for p in lk["pieces"]:
            assert worn[p["slot"]]["colour_hex"] == p["colour_hex"]

    # Wearing a prepared look, and switching back, builds nothing.
    t = logged_in.post(f"/api/tryons/{tid}/looks/2").json()
    assert t["status"] == "ready" and t["look"] == 2 and t["error"] is None
    assert logged_in.get(t["model_url"]).content == b"glTF"
    assert logged_in.get(f"/api/tryons/{tid}/looks").json()["wearing"] == 2
    assert logged_in.post(f"/api/tryons/{tid}/looks/0").json()["look"] is None
    assert logged_in.get(f"/api/tryons/{tid}/looks").json()["wearing"] == 0
    assert len(fakes["builds"]) == 1 + stylist.LOOKS
    assert logged_in.post(f"/api/tryons/{tid}/looks/{stylist.LOOKS + 1}").status_code == 404
    assert logged_in.get(f"/api/tryons/{tid}/looks/{stylist.LOOKS + 1}/picture.png").status_code == 404


def test_a_look_not_prepared_yet_is_built_when_tapped(logged_in, fakes, monkeypatch):
    monkeypatch.setattr(tryon, "prepare_looks", lambda tid: None)
    approved_avatar()
    tid = post(logged_in).json()["id"]
    r = logged_in.get(f"/api/tryons/{tid}/looks").json()
    assert r["preparing"] and not r["looks"][1]["ready"] and r["looks"][1]["picture_url"] is None
    assert logged_in.post(f"/api/tryons/{tid}/looks/2").status_code == 202
    t = logged_in.get(f"/api/tryons/{tid}").json()
    assert t["status"] == "ready" and t["look"] == 2 and len(fakes["builds"]) == 2
    assert logged_in.get(f"/api/tryons/{tid}/looks").json()["looks"][1]["picture_url"]


def test_a_failed_look_keeps_the_try_on(logged_in, fakes, monkeypatch):
    monkeypatch.setattr(tryon, "prepare_looks", lambda tid: None)
    approved_avatar()
    tid = post(logged_in).json()["id"]
    before = logged_in.get(f"/api/tryons/{tid}").json()

    def broken(out, **kw):
        raise makehuman.MakeHumanError("blender crashed")

    monkeypatch.setattr(makehuman, "build", broken)
    logged_in.post(f"/api/tryons/{tid}/looks/1")
    t = logged_in.get(f"/api/tryons/{tid}").json()
    assert t["status"] == "ready" and t["model_url"] == before["model_url"] and "try again" in t["error"]


def test_changing_the_type_drops_old_looks(logged_in, fakes, tmp_path):
    approved_avatar()
    tid = post(logged_in).json()["id"]
    logged_in.post(f"/api/tryons/{tid}/looks/1")
    folder = tmp_path / "tryons" / "1" / str(tid)
    assert list(folder.glob("look-*.glb"))
    logged_in.post(f"/api/tryons/{tid}/kind", json={"kind": "sweater"})
    t = logged_in.get(f"/api/tryons/{tid}").json()
    assert t["kind"] == "sweater" and t["look"] is None
    # The old garment's looks are gone; the new garment's are prepared again.
    assert len(list(folder.glob("look-*.glb"))) == stylist.LOOKS and all(f.with_suffix(".png").exists() for f in folder.glob("look-*.glb"))
    assert logged_in.get(f"/api/tryons/{tid}/looks").json()["wearing"] == 0


def test_no_looks_for_a_failed_try_on(logged_in, fakes):
    approved_avatar()
    fakes["model"] = FakeModel("handbag")
    tid = post(logged_in).json()["id"]
    assert logged_in.get(f"/api/tryons/{tid}/looks").json() == {"looks": [], "wearing": None,
                                                                "basics_picture_url": None, "preparing": False, "others": 0,
                                                                "best_tucked": None}
    assert logged_in.post(f"/api/tryons/{tid}/looks/1").status_code == 409


def test_a_new_try_on_never_shares_a_deleted_ones_file_urls(logged_in, fakes, monkeypatch):
    # SQLite gives the deleted newest try-on's number to the next: the browser kept the deleted
    # one's model a day under the same URL, so a new T-shirt showed the deleted track pants.
    import time
    approved_avatar()
    old = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert logged_in.delete(f"/api/tryons/{old['id']}").status_code == 204
    time.sleep(1.1)  # (made a second later: the stamp is in seconds)
    new = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert new["id"] == old["id"]  # (the number is reused)
    assert new["model_url"] != old["model_url"] and new["photo_url"] != old["photo_url"]


def test_white_stripes_on_a_white_ground_still_give_a_print():
    # A navy-and-white striped tee on a white ground: its white stripes went with the ground, and
    # the thin navy strips left had no whole patch for the swatch.
    img = np.full((640, 480, 3), 248, np.uint8)
    body = np.zeros(img.shape[:2], bool)
    body[120:560, 120:360] = True
    body[120:250, 60:420] = True  # (sleeves)
    stripes = (np.arange(640)[:, None] // 12) % 2 == 0
    img[body & stripes] = (33, 46, 77)
    img[body & ~stripes] = (246, 246, 248)
    fakes_model = FakeModel("t-shirt", ("a striped pattern",))  # (the image model sees the stripes)
    r = recognise.recognise(fakes_model, img, (0.05, 0.05, 0.95, 0.95))
    assert r.pattern == "patterned" and r.swatch is not None and r.swatch_m


def test_an_avaturn_graphic_tee_loses_its_graphic_and_its_name():
    from app.routers.tryons import worn_name
    tee = next(i for i in tryon.wardrobe.all_pieces() if i.id == "avaturn-3028-top") if any(
        i.id == "avaturn-3028-top" for i in tryon.wardrobe.all_pieces()) else None
    if tee is None:
        import pytest
        pytest.skip("no Avaturn outfits on this machine")
    assert worn_name(tee, True, "patterned") == worn_name(tee, True, "plain") == "T-shirt"
    assert tryon.smoothed(tee, "patterned")


def test_a_two_colour_print_is_made_crisp_and_still_tiles():
    stripes = np.where((np.arange(64)[:, None, None] // 4) % 2 == 0, [33, 46, 77], [246, 246, 248])
    sw = np.broadcast_to(stripes, (64, 64, 3)).astype(np.uint8)
    sw = (sw * 0.8 + np.roll(sw, 1, 0) * 0.2).astype(np.uint8)  # (blurred a little, as from a photo)
    c = recognise.crisp(sw)
    assert c is not None and c.shape == (256, 256, 3)
    px = c.reshape(-1, 3).astype(float)
    near = np.minimum(np.linalg.norm(px - [33, 46, 77], axis=1), np.linalg.norm(px - [246, 246, 248], axis=1))
    assert (near < 25).mean() > 0.85  # (all but the stripes' edges one colour or the other)
    assert 0.4 < (c.mean(2) < 128).mean() < 0.6  # (stripes as wide as before)
    assert recognise.crisp(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)) is None


def _breton(band: bool) -> tuple[np.ndarray, np.ndarray]:
    """A striped tee's cut-out: body and short sleeves, navy-and-white stripes, with (or without) a
    navy neckband and cuffs."""
    m = np.zeros((300, 300), bool)
    m[20:290, 80:220] = True  # body
    ends = {x: 110 - abs(x - 150) // 4 for x in [*range(20, 80), *range(220, 280)]}
    for x, y in ends.items():  # sleeves out to the sides, their ends slanting up (as photographed)
        m[20:y, x] = True
    stripes = (np.arange(300)[:, None] // 8) % 2 == 0
    img = np.where(stripes[..., None], [33, 46, 77], [246, 246, 248]).astype(np.uint8)
    img = np.broadcast_to(img, (300, 300, 3)).copy()
    if band:
        img[20:28, 80:220] = (33, 46, 77)
        for x, y in ends.items():
            img[y - 10:y, x] = (33, 46, 77)
    img[~m] = 255
    return img, m


def test_a_striped_tees_neckband_and_cuffs_are_one_colour():
    img, m = _breton(True)
    t = recognise.trims(img, m)
    assert set(t) == {"neck", "cuffs"} and t["neck"] == t["cuffs"] == "#212e4d"
    img, m = _breton(False)
    assert "cuffs" not in recognise.trims(img, m)  # (striped to the end: no cuffs of their own)


def test_trims_go_with_the_print_on_the_top_only():
    tee = tryon.item("avaturn-3028-top")
    if tee is None:
        import pytest
        pytest.skip("no Avaturn outfits on this machine")
    trims = {"neck": "#212e4d", "cuffs": "#212e4d"}
    g = tryon.outfit(tee, "male", "#212e4d", "patterned", own_clothes=True, print_file="p.png", print_m=0.5, trims=trims)
    assert g[0]["trims"] == trims
    g = tryon.outfit(tee, "male", "#212e4d", "plain", own_clothes=True, trims=trims)
    assert "trims" not in g[0]


def test_kinds_offered_are_those_the_avatar_can_wear(logged_in, fakes):
    approved_avatar()
    tid = post(logged_in).json()["id"]
    every = {k["kind"] for k in logged_in.get("/api/tryons/kinds").json()["kinds"]}
    assert {"dress", "skirt"} <= every  # (no try-on: all of them)
    mine = {k["kind"]: k["label"] for k in logged_in.get(f"/api/tryons/kinds?tryon_id={tid}").json()["kinds"]}
    assert not {"dress", "skirt", "flats"} & set(mine)  # (a man's avatar)
    assert {"t-shirt", "trousers", "shorts", "trainers"} <= set(mine)
