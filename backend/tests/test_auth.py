import os
import sys
import uuid
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import app
from database import init_db

client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_db():
    init_db()


def test_register_and_login_success():
    email = f"analyst_{uuid.uuid4().hex[:8]}@cyberdefense.io"
    # Register
    reg_resp = client.post("/auth/register", json={
        "full_name": "Alex Mercer",
        "email": email,
        "password": "SecurePassword123!"
    })
    assert reg_resp.status_code == 200
    reg_data = reg_resp.json()
    assert "token" in reg_data
    assert reg_data["user"]["email"] == email

    # Valid Login
    login_resp = client.post("/auth/login", json={
        "email": email,
        "password": "SecurePassword123!"
    })
    assert login_resp.status_code == 200
    data = login_resp.json()
    assert "token" in data
    assert data["user"]["email"] == email
    assert data["user"]["full_name"] == "Alex Mercer"

    # Profile me endpoint
    token = data["token"]
    me_resp = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == email


def test_invalid_login_rejected():
    resp = client.post("/auth/login", json={
        "email": "nonexistent_user@invalid.com",
        "password": "WrongPassword999"
    })
    assert resp.status_code == 401
    assert "detail" in resp.json()


def test_duplicate_registration_rejected():
    email = f"lead_{uuid.uuid4().hex[:8]}@enterprise.com"
    r1 = client.post("/auth/register", json={
        "full_name": "SOC Lead",
        "email": email,
        "password": "Password1234!"
    })
    assert r1.status_code == 200

    # Duplicate
    r2 = client.post("/auth/register", json={
        "full_name": "Another Name",
        "email": email,
        "password": "AnotherPassword!"
    })
    assert r2.status_code == 400
    assert "already exists" in r2.json()["detail"].lower()


def test_google_oauth_status_unconfigured():
    resp = client.get("/auth/google/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "configured" in data
    assert "message" in data

    # Attempting to login via Google when unconfigured should return 501
    if not data["configured"]:
        g_login = client.post("/auth/google", json={"credential": "mock_google_token"})
        assert g_login.status_code == 501
        assert "not configured" in g_login.json()["detail"].lower()


def test_google_gis_signin_client_id_only_and_security_checks(monkeypatch):
    client_id = "1234567890-testclient.apps.googleusercontent.com"
    monkeypatch.setenv("GOOGLE_CLIENT_ID", client_id)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)

    st = client.get("/auth/google/status")
    assert st.status_code == 200
    st_data = st.json()
    assert st_data["configured"] is True
    assert st_data["auth_mode"] == "gis_token"
    assert st_data["client_id"] == client_id

    import auth as auth_mod

    class _Resp:
        def __init__(self, code, payload):
            self.status_code = code
            self._payload = payload

        def json(self):
            return self._payload

    user_email = f"guser_{uuid.uuid4().hex[:8]}@gmail.com"

    class _ValidClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None, headers=None):
            if "tokeninfo" in url:
                return _Resp(200, {"aud": client_id, "expires_in": "3600", "email": user_email, "email_verified": "true"})
            return _Resp(200, {"email": user_email, "email_verified": True, "name": "Google Analyst"})

    monkeypatch.setattr(auth_mod.httpx, "AsyncClient", _ValidClient)
    resp = client.post("/auth/google", json={"access_token": "ya29.valid_mock_gis_token_1234567890"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["user"]["email"] == user_email
    assert body["user"]["full_name"] == "Google Analyst"
    assert body["user"]["auth_provider"] == "google"

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {body['token']}"})
    assert me.status_code == 200
    assert me.json()["email"] == user_email

    # Wrong audience must be rejected with 401
    class _BadAudClient(_ValidClient):
        async def get(self, url, params=None, headers=None):
            if "tokeninfo" in url:
                return _Resp(200, {"aud": "other-app.apps.googleusercontent.com", "expires_in": "3600"})
            return _Resp(200, {})

    monkeypatch.setattr(auth_mod.httpx, "AsyncClient", _BadAudClient)
    bad_resp = client.post("/auth/google", json={"access_token": "ya29.wrong_aud_mock_token_123456"})
    assert bad_resp.status_code == 401
    assert "audience" in bad_resp.json()["detail"].lower()

    # Unverified email must be rejected with 401
    class _UnverifiedEmailClient(_ValidClient):
        async def get(self, url, params=None, headers=None):
            if "tokeninfo" in url:
                return _Resp(200, {"aud": client_id, "expires_in": "3600"})
            return _Resp(200, {"email": "unverified@gmail.com", "email_verified": False, "name": "Unverified"})

    monkeypatch.setattr(auth_mod.httpx, "AsyncClient", _UnverifiedEmailClient)
    unv_resp = client.post("/auth/google", json={"access_token": "ya29.unverified_mock_token_123456"})
    assert unv_resp.status_code == 401
    assert "verified" in unv_resp.json()["detail"].lower()
