def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["database"] == "ok"
    assert r.json()["google_sign_in"] is False


def test_register_login_me_logout(client):
    r = client.post("/api/auth/register", json={"email": "A@Example.com", "password": "hunter2hunter2", "name": "A"})
    assert r.status_code == 201, r.text
    assert r.json()["email"] == "a@example.com"
    assert client.get("/api/auth/me").status_code == 200

    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401

    bad = client.post("/api/auth/login", json={"email": "a@example.com", "password": "wrongwrong"})
    assert bad.status_code == 401
    ok = client.post("/api/auth/login", json={"email": "a@example.com", "password": "hunter2hunter2"})
    assert ok.status_code == 200
    assert client.get("/api/auth/me").json()["has_password"] is True


def test_duplicate_and_short_password(client):
    body = {"email": "b@example.com", "password": "longenough1"}
    assert client.post("/api/auth/register", json=body).status_code == 201
    assert client.post("/api/auth/register", json=body).status_code == 409
    short = client.post("/api/auth/register", json={"email": "c@example.com", "password": "short"})
    assert short.status_code == 422


def test_google_not_configured(client):
    assert client.post("/api/auth/google", json={"credential": "x"}).status_code == 501


def test_tampered_cookie_rejected(client):
    client.cookies.set("fv_session", "not-a-jwt")
    assert client.get("/api/auth/me").status_code == 401
