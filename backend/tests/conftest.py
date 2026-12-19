import shutil

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "")
    monkeypatch.setenv("AVATAR_ENGINE", "basic")  # don't start Blender in tests
    monkeypatch.setenv("LOCAL_MODEL", "off")  # nor the vision-language model (tests fake it)
    monkeypatch.setenv("CLEANUP_EVERY_MIN", "0")  # the tests sweep by hand, at the times they choose
    from app import db
    from app.config import BACKEND_DIR, get_settings

    # Reuse already-downloaded MediaPipe models so tests don't hit the network.
    models = (BACKEND_DIR / "../data/models").resolve()
    if models.exists():
        shutil.copytree(models, tmp_path / "models", dirs_exist_ok=True)

    get_settings.cache_clear()
    db._engine = None
    from app import ratelimit
    from app.main import app

    ratelimit.reset()

    with TestClient(app, base_url="https://testserver") as c:
        yield c
    db._engine = None
    get_settings.cache_clear()


@pytest.fixture()
def logged_in(client):
    r = client.post("/api/auth/register", json={"email": "u@example.com", "password": "longenough1"})
    assert r.status_code == 201
    return client
