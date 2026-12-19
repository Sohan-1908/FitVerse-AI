"""Online: the backend serves the built website, slows password guessing and sends safe headers."""

from fastapi.testclient import TestClient


def test_the_built_website_is_served_with_its_routes(client: TestClient, tmp_path, monkeypatch):
    from app.config import get_settings

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "app-1a2b.js").write_text("js")
    (dist / "manifest.webmanifest").write_text("{}")
    monkeypatch.setenv("FRONTEND_DIST", str(dist))
    get_settings.cache_clear()
    assert client.get("/").text == "<html>app</html>"
    assert client.get("/try-on/14").text == "<html>app</html>"  # the app's own screens
    r = client.get("/assets/app-1a2b.js")
    assert r.text == "js" and "immutable" in r.headers["cache-control"]
    assert client.get("/manifest.webmanifest").text == "{}"
    assert client.get("/../config.py").text == "<html>app</html>"  # nothing outside the build
    assert client.get("/api/nothing-here").status_code == 404  # unknown API paths stay API errors
    assert client.get("/api/config").status_code == 200


def test_no_website_without_a_build(client: TestClient, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("FRONTEND_DIST", str(tmp_path / "none"))
    get_settings.cache_clear()
    assert client.get("/").status_code == 404


def test_safe_headers(client: TestClient):
    r = client.get("/api/config")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    assert "camera=(self)" in r.headers["permissions-policy"]


def test_password_guessing_is_paused(client: TestClient, monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("LOGIN_ATTEMPTS", "3")
    get_settings.cache_clear()
    assert client.post("/api/auth/register", json={"email": "a@example.com", "password": "right-password"}).status_code == 201
    client.post("/api/auth/logout")
    for _ in range(3):
        assert client.post("/api/auth/login", json={"email": "a@example.com", "password": "wrong"}).status_code == 401
    r = client.post("/api/auth/login", json={"email": "a@example.com", "password": "right-password"})
    assert r.status_code == 429 and "Too many attempts" in r.json()["detail"]
    # someone else, from another address, can still log in
    assert client.post("/api/auth/register", json={"email": "b@example.com", "password": "other-password"},
                       headers={"cf-connecting-ip": "203.0.113.9"}).status_code == 201
