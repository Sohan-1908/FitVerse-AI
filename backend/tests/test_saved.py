"""Compare & save, and "Your data": saved looks reload on a later visit, a copy of the user's data
can be downloaded, and deleting the account removes everything."""

import io
import zipfile

from sqlmodel import Session, select

from app import tryon
from app.db import get_engine
from app.models import Consent, SavedLook, User

from tests.test_tryons import FakeModel, approved_avatar, fakes, post  # noqa: F401  (fixture)
from app.tryon import recognise


def ready_tryon(client, fakes):  # noqa: F811
    approved_avatar()
    fakes["model"] = FakeModel("dress shirt", (recognise.SLEEVES["long"],))
    return post(client).json()["id"]


def test_save_a_look_and_see_it_on_a_later_visit(logged_in, fakes):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    basics = logged_in.post("/api/saved", json={"tryon_id": tid})
    assert basics.status_code == 201 and basics.json()["title"] == "Basics" and basics.json()["pieces"] == []
    logged_in.post(f"/api/tryons/{tid}/looks/2")
    look = logged_in.get(f"/api/tryons/{tid}/looks").json()["looks"][1]
    saved = logged_in.post("/api/saved", json={"tryon_id": tid}).json()
    assert saved["title"] == look["title"] and saved["pieces"] == look["pieces"] and saved["extras"] == look["extras"]
    assert saved["available"] and logged_in.get(saved["model_url"]).content == b"glTF"
    assert logged_in.get(saved["picture_url"]).content == b"PNG"
    # Saving the same look again doesn't make a second one.
    assert logged_in.post("/api/saved", json={"tryon_id": tid}).json()["id"] == saved["id"]

    # A later visit: log out and in, the saved looks are listed newest first.
    logged_in.post("/api/auth/logout")
    assert logged_in.get("/api/saved").status_code == 401
    logged_in.post("/api/auth/login", json={"email": "u@example.com", "password": "longenough1"})
    listed = logged_in.get("/api/saved").json()
    assert [s["id"] for s in listed] == [saved["id"], basics.json()["id"]]

    # Wearing a saved look again puts it back on its try-on.
    logged_in.post(f"/api/tryons/{tid}/looks/0")
    t = logged_in.post(f"/api/saved/{saved['id']}/wear").json()
    assert t["look"] == 2 and logged_in.get(f"/api/tryons/{tid}/looks").json()["wearing"] == 2


def test_a_saved_look_whose_model_went_is_dressed_again(logged_in, fakes):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    logged_in.post(f"/api/tryons/{tid}/looks/1")
    saved = logged_in.post("/api/saved", json={"tryon_id": tid}).json()
    with Session(get_engine()) as s:
        row = s.get(SavedLook, saved["id"])
        t = s.get(tryon.TryOn, tid)
        folder = tryon.tryon_dir(t.user_id, t.id)
        (folder / tryon.saved_file(row)).unlink()
        garments = row.garments
    gone = logged_in.get("/api/saved").json()[0]
    assert not gone["available"] and gone["model_url"] is None
    assert logged_in.post(f"/api/saved/{saved['id']}/wear").status_code == 409
    builds = len(fakes["builds"])
    assert logged_in.post(f"/api/saved/{saved['id']}/redress").status_code == 202
    assert len(fakes["builds"]) == builds + 1 and fakes["builds"][-1]["garments"] == garments
    assert logged_in.get("/api/saved").json()[0]["available"]


def test_saved_looks_are_private_and_deletable(logged_in, fakes):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    sid = logged_in.post("/api/saved", json={"tryon_id": tid}).json()["id"]
    logged_in.post("/api/auth/logout")
    logged_in.post("/api/auth/register", json={"email": "other@example.com", "password": "longenough1"})
    assert logged_in.get("/api/saved").json() == []
    assert logged_in.get(f"/api/saved/{sid}/model.glb").status_code == 404
    assert logged_in.delete(f"/api/saved/{sid}").status_code == 404
    assert logged_in.post("/api/saved", json={"tryon_id": tid}).status_code == 404
    logged_in.post("/api/auth/logout")
    logged_in.post("/api/auth/login", json={"email": "u@example.com", "password": "longenough1"})
    assert logged_in.delete(f"/api/saved/{sid}").status_code == 204
    assert logged_in.get("/api/saved").json() == []
    # Deleting a try-on takes its saved looks with it.
    logged_in.post("/api/saved", json={"tryon_id": tid})
    assert logged_in.delete(f"/api/tryons/{tid}").status_code == 204
    assert logged_in.get("/api/saved").json() == []


def test_your_data_summary_and_download(logged_in, fakes):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    logged_in.post("/api/saved", json={"tryon_id": tid})
    with Session(get_engine()) as s:
        user = s.exec(select(User)).one()
        s.add(Consent(user_id=user.id, kind="avatar_import"))
        s.commit()
    a = logged_in.get("/api/account").json()
    assert (a["email"], a["avatars"], a["tryons"], a["saved_looks"]) == ("u@example.com", 1, 1, 1)
    assert [c["kind"] for c in a["consents"]] == ["avatar_import"] and a["stored_mb"] >= 0
    r = logged_in.get("/api/account/export")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(z.namelist())
    assert "fitverse-data.json" in names and f"tryons/{tid}/garment.webp" in names
    assert f"tryons/{tid}/tryon.glb" in names
    data = z.read("fitverse-data.json").decode()
    assert "u@example.com" in data and "password_hash" not in data


def test_deleting_the_account_removes_everything(logged_in, fakes, tmp_path):  # noqa: F811
    tid = ready_tryon(logged_in, fakes)
    logged_in.post("/api/saved", json={"tryon_id": tid})
    assert (tmp_path / "tryons" / "1").exists()
    assert logged_in.request("DELETE", "/api/account", json={"confirm": "delete"}).status_code == 422
    assert logged_in.request("DELETE", "/api/account", json={"confirm": "DELETE"}).status_code == 204
    assert not (tmp_path / "tryons" / "1").exists() and not (tmp_path / "avatars" / "1").exists()
    assert logged_in.get("/api/auth/me").status_code == 401  # logged out
    with Session(get_engine()) as s:
        assert s.exec(select(User)).all() == [] and s.exec(select(SavedLook)).all() == []
    assert logged_in.post("/api/auth/login", json={"email": "u@example.com", "password": "longenough1"}).status_code == 401
