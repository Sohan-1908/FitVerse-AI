import json
import subprocess

import pytest

from app import garments
from app.avatar import makehuman


def test_catalogue_file_is_valid():
    items = garments.load_catalogue()
    assert len(items) >= 10  # Phase 3: at least 10 items
    assert {i.category for i in items} == set(garments.CATEGORIES)
    assert all(i.license == "CC0" for i in items)
    for sex in ("male", "female"):  # each body type gets at least a top, a bottom and shoes
        cats = {i.category for i in items if sex in i.fits}
        assert {"tops", "bottoms", "shoes"} <= cats
    assert all(i.body in i.fits for i in items)


def test_catalogue_assets_are_installed():
    clothes = makehuman.user_resources() / "extensions/.user/user_default/mpfb/data/clothes"
    if not clothes.is_dir():
        pytest.skip("MakeHuman assets not installed on this machine")
    names = [i.asset.split(":")[0].split("@")[0] for i in garments.load_catalogue()]  # (@shorts: the trousers, cut)
    missing = [n for n in names if not (clothes / n / f"{n}.mhclo").exists()]
    assert not missing


def test_catalogue_rejects_duplicates_and_non_cc0(tmp_path):
    item = {"id": "a-tee", "name": "Tee", "kind": "t-shirt", "shape": "a tee", "category": "tops", "fits": ["male"], "body": "male", "asset": "x"}
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"items": [item, item]}))
    with pytest.raises(ValueError, match="duplicate"):
        garments.load_catalogue(f)
    f.write_text(json.dumps({"items": [{**item, "license": "CC-BY"}]}))
    with pytest.raises(ValueError):
        garments.load_catalogue(f)
    f.write_text(json.dumps({"items": [{**item, "asset": "suit:top"}]}))  # the upper piece of an outfit
    assert garments.load_catalogue(f)[0].asset == "suit:top"
    f.write_text(json.dumps({"items": [{**item, "asset": "suit:bottom"}]}))
    with pytest.raises(ValueError):
        garments.load_catalogue(f)


def test_list_needs_login(client):
    assert client.get("/api/garments").status_code == 401


def test_list_and_filter(logged_in):
    r = logged_in.get("/api/garments")
    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == len(garments.load_catalogue())
    assert body["building"] is False  # tests run without Blender
    first = body["items"][0]
    assert first["ready"] is False and first["thumb_url"] is None and first["license"] == "CC0"

    shoes = logged_in.get("/api/garments", params={"category": "shoes"}).json()["items"]
    assert shoes and all(g["category"] == "shoes" for g in shoes)
    men = logged_in.get("/api/garments", params={"fits": "male"}).json()["items"]
    assert men and all("male" in g["fits"] for g in men)
    assert logged_in.get("/api/garments", params={"category": "hats"}).status_code == 422


def _fake_render(g):
    d = garments.garments_dir() / g.id
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.glb").write_bytes(b"glTF")
    (d / "thumb.webp").write_bytes(b"RIFF....WEBP")
    (d / "info.json").write_text(json.dumps({"asset": g.asset, "body": g.body, "built_at": 123}))


def test_built_garment_is_served(logged_in):
    g = garments.load_catalogue()[0]
    _fake_render(g)
    out = logged_in.get(f"/api/garments/{g.id}").json()
    assert out["ready"] is True
    assert out["model_url"] == f"/api/garments/{g.id}/model.glb?v=123"
    r = logged_in.get(out["model_url"])
    assert r.status_code == 200 and r.content == b"glTF"
    assert r.headers["content-type"] == "model/gltf-binary"
    assert logged_in.get(out["thumb_url"]).headers["content-type"] == "image/webp"
    # A render made for another asset or body is stale.
    info = garments.garments_dir() / g.id / "info.json"
    info.write_text(json.dumps({"asset": "something-else", "body": g.body}))
    assert logged_in.get(f"/api/garments/{g.id}").json()["ready"] is False
    assert logged_in.get(f"/api/garments/{g.id}/model.glb").status_code == 404


def test_unknown_garment_404(logged_in):
    assert logged_in.get("/api/garments/nope").status_code == 404
    assert logged_in.get("/api/garments/..%2F..%2Ffitverse.db/model.glb").status_code == 404


def test_seed_removes_dropped_items(client):
    from sqlmodel import Session, select

    from app.db import get_engine
    from app.models import Garment

    items = garments.load_catalogue()
    with Session(get_engine()) as s:
        assert garments.seed(s, items[:3]) == 3
        assert {g.id for g in s.exec(select(Garment)).all()} == {i.id for i in items[:3]}


def test_build_runs_blender_and_converts_thumbs(client, monkeypatch, tmp_path):
    from PIL import Image

    monkeypatch.setattr(makehuman, "blender_exe", lambda: tmp_path / "blender.exe")
    monkeypatch.setattr(makehuman, "available", lambda: True)
    items = garments.load_catalogue()[:2]
    seen = {}

    def run(cmd, **kw):
        if str(garments.OUTLINE_SCRIPT) in cmd:  # (the outlines of those built)
            seen["outlines"] = cmd[cmd.index("--") + 2:]
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        job = json.loads(open(cmd[-1], encoding="utf-8").read())
        seen.update(job=job, env=kw["env"])
        lines = []
        for it in job["items"]:
            d = garments.garments_dir() / it["id"]
            d.mkdir(parents=True, exist_ok=True)
            if it["id"] == items[0].id:
                (d / "model.glb").write_bytes(b"glTF")
                Image.new("RGBA", (8, 8), (200, 0, 0, 255)).save(d / "thumb.png")
                lines.append("ITEM " + json.dumps({"id": it["id"], "ok": True, "glb_kb": 1}))
            else:
                lines.append("ITEM " + json.dumps({"id": it["id"], "ok": False, "error": "bad mesh"}))
        return subprocess.CompletedProcess(cmd, 0, stdout="noise\n" + "\n".join(lines) + "\nRESULT {}", stderr="")

    monkeypatch.setattr(garments.subprocess, "run", run)
    reports = garments.build(items)
    assert [r["ok"] for r in reports] == [True, False]
    assert seen["job"]["items"][0] == {"id": items[0].id, "asset": items[0].asset, "body": items[0].body}
    assert seen["env"]["BLENDER_USER_RESOURCES"].endswith("blender_user")
    d = garments.garments_dir() / items[0].id
    assert (d / "thumb.webp").exists() and not (d / "thumb.png").exists()
    assert garments.is_built(items[0]) and not garments.is_built(items[1])
    assert seen["outlines"] == [items[0].id]


def test_build_without_blender_fails_clearly(client):
    with pytest.raises(garments.BuildError, match="not set up"):
        garments.build(garments.load_catalogue()[:1])
