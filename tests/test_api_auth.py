from fastapi.testclient import TestClient

from quantfund.api import main


def test_api_is_open_for_local_development_when_no_key_configured(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", None)
    client = TestClient(main.app)
    assert client.get("/api/strategies").status_code == 200
    assert client.get("/api/auth/status").json() == {
        "auth_required": False,
        "authenticated": True,
        "session_ttl_seconds": None,
    }


def test_api_key_header_protects_api_endpoints(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", "test-secret")
    client = TestClient(main.app)
    assert client.get("/api/strategies").status_code == 401
    assert client.get("/api/strategies", headers={"X-API-Key": "wrong"}).status_code == 401
    response = client.get("/api/strategies", headers={"X-API-Key": "test-secret"})
    assert response.status_code == 200


def test_browser_login_sets_http_only_session_and_logout_revokes_it(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", "test-secret")
    client = TestClient(main.app)
    assert client.get("/api/auth/status").json()["authenticated"] is False
    wrong = client.post("/api/auth/login", json={"api_key": "wrong"})
    assert wrong.status_code == 401
    login = client.post("/api/auth/login", json={"api_key": "test-secret"})
    assert login.status_code == 200
    assert login.json()["authenticated"] is True
    cookie = client.cookies.get("quantfund_session")
    assert cookie
    assert client.get("/api/strategies").status_code == 200
    logout = client.post("/api/auth/logout")
    assert logout.status_code == 200
    assert client.get("/api/strategies").status_code == 401


def test_expired_signed_session_is_rejected(monkeypatch):
    import time

    monkeypatch.setattr(main.settings, "api_key", "test-secret")
    client = TestClient(main.app)
    old_timestamp = int(time.time()) - main.SESSION_TTL_SECONDS - 10
    token = f"{old_timestamp}.{main._session_signature(old_timestamp)}"
    client.cookies.set(main.SESSION_COOKIE, token)
    assert client.get("/api/strategies").status_code == 401


def test_readiness_endpoint_reports_persistence_status(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", None)
    response = TestClient(main.app).get("/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "persistence": "sqlite",
        "live_execution": False,
    }
