import io

import cv2
import numpy as np
import pytest
from PIL import Image

from app.avatar import build, measure, mesh
from app.avatar.detect import Pose

MEAS = {
    "height": 175, "shoulder_width": 44, "chest_width": 33, "chest_depth": 24, "waist_width": 29,
    "waist_depth": 21, "hip_width": 35, "hip_depth": 25, "thigh_width": 17, "upper_arm_length": 31,
    "forearm_length": 26, "hip_joint_spacing": 18,
}
LEVELS = {"shoulder": 0.18, "chest": 0.27, "waist": 0.39, "hip_joint": 0.48, "hip": 0.5, "crotch": 0.53,
          "knee": 0.72, "ankle": 0.96}


def jpeg(colour=(128, 128, 128), size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, "JPEG")
    return buf.getvalue()


# ---------- geometry ----------

def test_body_mesh_matches_height_and_exports_glb():
    scene = mesh.build_body(MEAS, LEVELS, None)
    body = scene.geometry["body"]
    lo, hi = body.bounds
    assert lo[1] == pytest.approx(0, abs=0.01)
    assert hi[1] == pytest.approx(1.75, abs=0.05)
    assert mesh.export_glb(scene)[:4] == b"glTF"


def test_wider_measurements_make_wider_body():
    slim = mesh.build_body(MEAS, LEVELS, None).geometry["body"]
    wide = mesh.build_body({**MEAS, "waist_width": 38, "hip_width": 42}, LEVELS, None).geometry["body"]
    assert wide.extents[0] >= slim.extents[0]
    assert wide.volume > slim.volume


# ---------- measurement on a synthetic silhouette ----------

def synthetic_front(px_per_cm=4.0, height_cm=175):
    """Draw a simple standing figure with arms held out, plus matching landmarks."""
    Hc = height_cm * px_per_cm
    W, H = 1000, int(Hc + 80)
    top = 40
    y = lambda f: top + f * Hc  # noqa: E731
    cx = W / 2
    m = np.zeros((H, W), np.uint8)
    cm = lambda v: v * px_per_cm  # noqa: E731
    cv2.ellipse(m, (int(cx), int(y(0.065))), (int(cm(8)), int(cm(11.5))), 0, 0, 360, 255, -1)  # head
    cv2.rectangle(m, (int(cx - cm(6)), int(y(0.12))), (int(cx + cm(6)), int(y(0.19))), 255, -1)  # neck
    torso = np.array([[cx - cm(20), y(0.18)], [cx + cm(20), y(0.18)], [cx + cm(15), y(0.39)],
                      [cx + cm(17.5), y(0.5)], [cx + cm(17.5), y(0.53)], [cx - cm(17.5), y(0.53)],
                      [cx - cm(17.5), y(0.5)], [cx - cm(15), y(0.39)]], np.int32)
    cv2.fillPoly(m, [torso], 255)
    for s in (-1, 1):
        leg = np.array([[cx + s * cm(1), y(0.5)], [cx + s * cm(17.5), y(0.5)], [cx + s * cm(13), y(0.97)],
                        [cx + s * cm(5), y(0.97)]], np.int32)
        cv2.fillPoly(m, [leg], 255)
        cv2.line(m, (int(cx + s * cm(20)), int(y(0.19))), (int(cx + s * cm(38)), int(y(0.45))), 255, int(cm(8)))
    lm = np.zeros((33, 4), np.float32)
    lm[:, 3] = 1.0

    def put(i, x, yy):
        lm[i, 0], lm[i, 1] = x / W, yy / H

    put(0, cx, y(0.07))
    put(11, cx + cm(18), y(0.19)); put(12, cx - cm(18), y(0.19))  # noqa: E702
    put(13, cx + cm(28), y(0.32)); put(14, cx - cm(28), y(0.32))  # noqa: E702
    put(15, cx + cm(36), y(0.44)); put(16, cx - cm(36), y(0.44))  # noqa: E702
    put(19, cx + cm(38), y(0.48)); put(20, cx - cm(38), y(0.48))  # noqa: E702
    put(23, cx + cm(9), y(0.48)); put(24, cx - cm(9), y(0.48))  # noqa: E702
    put(25, cx + cm(9), y(0.72)); put(26, cx - cm(9), y(0.72))  # noqa: E702
    put(27, cx + cm(9), y(0.955)); put(28, cx - cm(9), y(0.955))  # noqa: E702
    for i in (29, 30, 31, 32):
        put(i, cx, top + Hc)
    return Pose(lm=lm, mask=m.astype(np.float32) / 255, width=W, height=H)


def test_measure_synthetic_front():
    out = measure.measure(synthetic_front(), None, 175)
    m = out["measurements_cm"]
    assert m["height"] == 175
    assert m["hip_width"] == pytest.approx(35, abs=2.5)
    assert m["waist_width"] < m["hip_width"]
    assert out["levels"]["shoulder"] < out["levels"]["waist"] < out["levels"]["knee"]
    assert any("side photo" in w for w in out["warnings"])


def test_measure_scales_with_height():
    small = measure.measure(synthetic_front(), None, 160)["measurements_cm"]
    tall = measure.measure(synthetic_front(), None, 190)["measurements_cm"]
    assert tall["hip_width"] > small["hip_width"]


# ---------- API ----------

def test_requires_login(client):
    assert client.get("/api/avatars").status_code == 401


def test_rejects_without_consent_or_bad_files(logged_in):
    files = {"face": ("f.jpg", jpeg(), "image/jpeg"), "front": ("b.jpg", jpeg(), "image/jpeg")}
    r = logged_in.post("/api/avatars", data={"height_cm": "175", "consent": "false"}, files=files)
    assert r.status_code == 422
    bad = {"face": ("f.txt", b"hello", "text/plain"), "front": ("b.jpg", jpeg(), "image/jpeg")}
    r = logged_in.post("/api/avatars", data={"height_cm": "175", "consent": "true"}, files=bad)
    assert r.status_code == 422


def test_full_flow_with_fake_builder(logged_in, monkeypatch):
    def fake_run(avatar_id):
        from sqlmodel import Session

        from app.config import get_settings
        from app.db import get_engine
        from app.models import Avatar

        with Session(get_engine()) as s:
            a = s.get(Avatar, avatar_id)
            out = build.avatar_dir(a.user_id, a.id)
            out.mkdir(parents=True)
            (out / "avatar.glb").write_bytes(mesh.export_glb(mesh.build_body(MEAS, LEVELS, None)))
            a.glb_path = str((out / "avatar.glb").relative_to(get_settings().data_path))
            a.status = "review"
            a.shape_params = {"measurements_cm": MEAS, "warnings": []}
            s.add(a)
            s.commit()
        import shutil

        shutil.rmtree(build.captures_dir(avatar_id))

    monkeypatch.setattr(build, "run", fake_run)
    files = {"face": ("f.jpg", jpeg(), "image/jpeg"), "front": ("b.jpg", jpeg(), "image/jpeg")}
    r = logged_in.post("/api/avatars", data={"height_cm": "175", "consent": "true", "body_type": "female"}, files=files)
    assert r.status_code == 202, r.text
    aid = r.json()["id"]
    assert r.json()["body_type"] == "female"

    a = logged_in.get(f"/api/avatars/{aid}").json()
    assert a["status"] == "review" and a["model_url"]
    assert logged_in.get("/api/avatars/active").status_code == 404
    glb = logged_in.get(a["model_url"])
    assert glb.status_code == 200 and glb.content[:4] == b"glTF"

    assert logged_in.post(f"/api/avatars/{aid}/approve").json()["is_active"] is True
    assert logged_in.get("/api/avatars/active").json()["id"] == aid

    # another user cannot see it
    logged_in.post("/api/auth/logout")
    logged_in.post("/api/auth/register", json={"email": "other@example.com", "password": "longenough1"})
    assert logged_in.get(f"/api/avatars/{aid}").status_code == 404
    assert logged_in.get(f"/api/avatars/{aid}/model.glb").status_code == 404


def test_real_pipeline_fails_cleanly_without_a_person(logged_in):
    files = {"face": ("f.jpg", jpeg(size=(320, 320)), "image/jpeg"),
             "front": ("b.jpg", jpeg(size=(320, 480)), "image/jpeg")}
    r = logged_in.post("/api/avatars", data={"height_cm": "170", "consent": "true"}, files=files)
    assert r.status_code == 202
    a = logged_in.get(f"/api/avatars/{r.json()['id']}").json()
    assert a["status"] == "failed"
    assert "face" in a["error"].lower()
    assert not build.captures_dir(a["id"]).exists()  # raw photos deleted


def test_delete(logged_in, monkeypatch):
    monkeypatch.setattr(build, "run", lambda _id: None)
    files = {"face": ("f.jpg", jpeg(), "image/jpeg"), "front": ("b.jpg", jpeg(), "image/jpeg")}
    aid = logged_in.post("/api/avatars", data={"height_cm": "175", "consent": "true"}, files=files).json()["id"]
    assert logged_in.delete(f"/api/avatars/{aid}").status_code == 409  # still processing



def test_rejects_unknown_body_type(logged_in):
    files = {"face": ("f.jpg", jpeg(), "image/jpeg"), "front": ("b.jpg", jpeg(), "image/jpeg")}
    r = logged_in.post("/api/avatars", data={"height_cm": "175", "consent": "true", "body_type": "x"}, files=files)
    assert r.status_code == 422


# ---------- MakeHuman (Blender) engine ----------


def test_makehuman_off_in_basic_mode(client):
    from app.avatar import makehuman

    assert makehuman.available() is False
    assert client.get("/api/health").json()["avatar_engine"] == "basic"


def _fake_blender(monkeypatch, tmp_path, stdout, write=True):
    import subprocess

    from app.avatar import makehuman

    monkeypatch.setattr(makehuman, "blender_exe", lambda: tmp_path / "blender.exe")
    seen = {}

    def run(cmd, **kw):
        import json as _json

        job = _json.loads(open(cmd[-1], encoding="utf-8").read())
        seen.update(job=job, env=kw["env"])
        if write:
            open(job["out"], "wb").write(b"glTF")
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(makehuman.subprocess, "run", run)
    return seen


def test_makehuman_build_passes_job_and_reads_result(client, monkeypatch, tmp_path):
    from app.avatar import makehuman

    seen = _fake_blender(monkeypatch, tmp_path, 'noise\nRESULT {"ok": true, "weight_macro": 0.4}\n')
    out = tmp_path / "a.glb"
    r = makehuman.build(out, gender="female", height_cm=165, girths_cm={"chest": 90, "waist": None},
                        skin_hex="#aa8866", hair_hex=None, eye_colour="purple")
    assert r["weight_macro"] == 0.4
    job = seen["job"]
    assert job["gender"] == "female" and job["girths_cm"] == {"chest": 90.0}
    assert job["eye_colour"] == "brown"  # unknown colours fall back
    assert seen["env"]["BLENDER_USER_RESOURCES"].endswith("blender_user")


def test_makehuman_build_reports_failure(client, monkeypatch, tmp_path):
    from app.avatar import makehuman

    _fake_blender(monkeypatch, tmp_path, 'RESULT {"ok": false, "error": "boom"}', write=False)
    with pytest.raises(makehuman.MakeHumanError, match="boom"):
        makehuman.build(tmp_path / "a.glb", gender="male", height_cm=180, girths_cm={}, skin_hex=None, hair_hex=None)
    _fake_blender(monkeypatch, tmp_path, "crashed", write=False)
    with pytest.raises(makehuman.MakeHumanError):
        makehuman.build(tmp_path / "a.glb", gender="male", height_cm=180, girths_cm={}, skin_hex=None, hair_hex=None)


def test_eye_colour_defaults_to_brown_without_irises():
    from app.avatar.appearance import eye_colour

    rgb = np.full((200, 200, 3), 120, np.uint8)
    assert eye_colour(rgb, np.zeros((468, 3), np.float32)) == "brown"
    lm = np.zeros((478, 3), np.float32)
    lm[468:, :2] = 0.5  # zero-size iris
    assert eye_colour(rgb, lm) == "brown"


def test_eye_colour_sees_clear_blue():
    from app.avatar.appearance import eye_colour

    rgb = np.full((200, 200, 3), 200, np.uint8)
    cv2.circle(rgb, (60, 100), 10, (70, 120, 200), -1)
    cv2.circle(rgb, (140, 100), 10, (70, 120, 200), -1)
    lm = np.zeros((478, 3), np.float32)
    for centre, (cx, cy) in ((468, (60, 100)), (473, (140, 100))):
        lm[centre, :2] = (cx / 200, cy / 200)
        for i, (dx, dy) in enumerate(((10, 0), (0, 10), (-10, 0), (0, -10))):
            lm[centre + 1 + i, :2] = ((cx + dx) / 200, (cy + dy) / 200)
    assert eye_colour(rgb, lm) in {"blue", "lightblue"}
