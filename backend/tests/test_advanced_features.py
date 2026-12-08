"""
Automated Tests for Advanced MailShield AI Features:
1. Gmail OAuth 2.0 Read-Only Integration (unconfigured 501, auth URL, encrypted storage, mocked inbox & analysis)
2. QR Code Phishing Detection (image attachment, inline base64 HTML, standalone image, benign vs malicious)
3. Domain Impersonation Detection (homoglyph, typosquatting, subdomain spoofing, punycode, display-name spoof, trusted env config)
4. Bulk Email Scanning (multi-.eml batch, summary stats, mixed valid/invalid isolation, batch count limit)
5. Advanced Attachment Analysis (macro-enabled .xlsm with vbaProject.bin, ClamAV status, zero execution)
6. Explainable Threat Reports (risk_score, report_breakdown sections)
7. Downloadable PDF Security Report (valid PDF bytes, privacy omission check)
"""
import base64
import io
import os
import sys
import uuid
import zipfile
from email.message import EmailMessage
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import qrcode
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import app
from database import get_gmail_token, init_db
import domain_impersonation
import gmail_integration

client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_db():
    init_db()


def _make_qr_png_bytes(payload: str) -> bytes:
    qr = qrcode.make(payload)
    buf = io.BytesIO()
    qr.save(buf, format="PNG")
    return buf.getvalue()


def _register_and_get_headers():
    email_addr = f"sec_{uuid.uuid4().hex[:8]}@mailshield.test"
    r = client.post("/auth/register", json={
        "full_name": "Test Analyst",
        "email": email_addr,
        "password": "StrongPassword123!",
    })
    assert r.status_code == 200
    token = r.json()["token"]
    return {"Authorization": f"Bearer {token}"}, r.json()["user"]["id"]


# --- 1. Gmail OAuth 2.0 Integration ---

def test_gmail_status_unconfigured_and_auth_url_501(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)

    st = client.get("/gmail/status")
    assert st.status_code == 200
    body = st.json()
    assert body["configured"] is False
    assert body["connected"] is False
    assert body["scope"] == "https://www.googleapis.com/auth/gmail.readonly"

    # Auth required on /gmail/auth-url
    assert client.get("/gmail/auth-url").status_code == 401

    headers, _ = _register_and_get_headers()
    auth_res = client.get("/gmail/auth-url", headers=headers)
    assert auth_res.status_code == 501


def test_gmail_oauth_flow_encrypted_tokens_and_mocked_scan(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "test-client-secret-xyz")

    headers, user_id = _register_and_get_headers()

    auth_res = client.get("/gmail/auth-url", headers=headers)
    assert auth_res.status_code == 200
    auth_url = auth_res.json()["auth_url"]
    assert "gmail.readonly" in auth_url
    assert "test-client-id.apps.googleusercontent.com" in auth_url

    # Extract state from auth_url and verify HMAC state binds to user_id
    state = auth_url.split("state=")[1].split("&")[0]
    from urllib.parse import unquote
    state = unquote(state)
    assert gmail_integration.verify_oauth_state(state) == user_id

    # Verify token encryption at rest in SQLite
    raw_secret_token = "ya29.super-secret-oauth-token-value"
    enc_val = gmail_integration.encrypt_token(raw_secret_token)
    assert raw_secret_token not in enc_val
    assert gmail_integration.decrypt_token(enc_val) == raw_secret_token

    # Simulate OAuth callback exchange via mocked httpx responses
    mock_token_resp = MagicMock(status_code=200)
    mock_token_resp.json.return_value = {
        "access_token": raw_secret_token,
        "refresh_token": "1//refresh-secret",
        "expires_in": 3600,
        "scope": gmail_integration.GMAIL_READONLY_SCOPE,
    }
    mock_prof_resp = MagicMock(status_code=200)
    mock_prof_resp.json.return_value = {"emailAddress": "analyst@gmail.com"}

    mock_http = AsyncMock()
    mock_http.post.return_value = mock_token_resp
    mock_http.get.return_value = mock_prof_resp
    mock_http.__aenter__.return_value = mock_http

    with patch("gmail_integration.httpx.AsyncClient", return_value=mock_http):
        cb_res = client.get(f"/gmail/callback?code=auth_code_123&state={state}")
    assert cb_res.status_code == 200
    assert "analyst@gmail.com" in cb_res.text

    stored = get_gmail_token(user_id)
    assert stored is not None
    assert stored["access_token_enc"] != raw_secret_token
    assert stored["scope"] == gmail_integration.GMAIL_READONLY_SCOPE

    # Status should now report connected
    st = client.get("/gmail/status", headers=headers)
    assert st.status_code == 200
    assert st.json()["connected"] is True
    assert st.json()["gmail_email"] == "analyst@gmail.com"

    # Mock listing & analyzing a Gmail message
    sample_eml = (
        b"From: PayPal Alert <support@paypa1.com>\r\n"
        b"To: analyst@gmail.com\r\n"
        b"Subject: URGENT: Account Verification Required\r\n"
        b"DKIM-Signature: NONE\r\n\r\n"
        b"Please verify at http://paypa1.com/login\r\n"
    )
    with patch("app.list_gmail_messages", new=AsyncMock(return_value=[{
        "id": "msg_001", "subject": "URGENT: Account Verification Required",
        "sender": "support@paypa1.com", "date": "2026-12-08", "snippet": "Please verify..."
    }])):
        list_res = client.get("/gmail/messages", headers=headers)
        assert list_res.status_code == 200
        assert len(list_res.json()["messages"]) == 1

    with patch("app.fetch_raw_gmail_message", new=AsyncMock(return_value=sample_eml)):
        ana_res = client.post("/gmail/analyze/msg_001", headers=headers)
        assert ana_res.status_code == 200
        ana_body = ana_res.json()
        assert ana_body["risk_level"] == "Critical"
        assert ana_body["domain_impersonation"]["impersonation_detected"] is True

    # Disconnect clears tokens
    disc = client.post("/gmail/disconnect", headers=headers)
    assert disc.status_code == 200
    assert get_gmail_token(user_id) is None


def test_gmail_gis_client_id_only_verification_and_scanning(monkeypatch):
    """Tests Option B: GIS Client-ID-only OAuth without GOOGLE_CLIENT_SECRET."""
    client_id = "gis-only-client-123.apps.googleusercontent.com"
    monkeypatch.setenv("GOOGLE_CLIENT_ID", client_id)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)

    headers, user_id = _register_and_get_headers()

    # 1. Status must report configured=True and auth_mode='gis_token' without Client Secret
    st = client.get("/gmail/status", headers=headers)
    assert st.status_code == 200
    st_body = st.json()
    assert st_body["configured"] is True
    assert st_body["auth_mode"] == "gis_token"
    assert st_body["client_id"] == client_id
    assert st_body["scope"] == gmail_integration.GMAIL_READONLY_SCOPE

    # 2. Invalid audience rejected
    bad_aud_info = MagicMock(status_code=200)
    bad_aud_info.json.return_value = {
        "aud": "different-attacker-client.apps.googleusercontent.com",
        "scope": gmail_integration.GMAIL_READONLY_SCOPE,
        "expires_in": "3500",
    }
    mock_http_aud = AsyncMock()
    mock_http_aud.get.return_value = bad_aud_info
    mock_http_aud.__aenter__.return_value = mock_http_aud

    with patch("gmail_integration.httpx.AsyncClient", return_value=mock_http_aud):
        r_aud = client.post("/gmail/connect-token", json={"access_token": "ya29.token_wrong_audience_123456"}, headers=headers)
    assert r_aud.status_code == 400
    assert "audience" in r_aud.json()["detail"].lower()
    assert get_gmail_token(user_id) is None

    # 3. Missing gmail.readonly scope rejected
    bad_scope_info = MagicMock(status_code=200)
    bad_scope_info.json.return_value = {
        "aud": client_id,
        "scope": "openid email",
        "expires_in": "3500",
    }
    mock_http_scope = AsyncMock()
    mock_http_scope.get.return_value = bad_scope_info
    mock_http_scope.__aenter__.return_value = mock_http_scope

    with patch("gmail_integration.httpx.AsyncClient", return_value=mock_http_scope):
        r_scope = client.post("/gmail/connect-token", json={"access_token": "ya29.token_missing_scope_123456"}, headers=headers)
    assert r_scope.status_code == 400
    assert "gmail.readonly" in r_scope.json()["detail"].lower()
    assert get_gmail_token(user_id) is None

    # 4. Valid GIS token verified, encrypted at rest, and enables inbox + email analysis
    valid_token = "ya29.valid_gis_readonly_token_987654321"
    good_info = MagicMock(status_code=200)
    good_info.json.return_value = {
        "aud": client_id,
        "azp": client_id,
        "scope": f"openid {gmail_integration.GMAIL_READONLY_SCOPE}",
        "expires_in": "3599",
    }
    good_prof = MagicMock(status_code=200)
    good_prof.json.return_value = {"emailAddress": "gis_user@gmail.com"}

    mock_http_ok = AsyncMock()
    mock_http_ok.get.side_effect = [good_info, good_prof]
    mock_http_ok.__aenter__.return_value = mock_http_ok

    with patch("gmail_integration.httpx.AsyncClient", return_value=mock_http_ok):
        r_ok = client.post("/gmail/connect-token", json={"access_token": valid_token}, headers=headers)
    assert r_ok.status_code == 200
    assert r_ok.json()["connected"] is True
    assert r_ok.json()["gmail_email"] == "gis_user@gmail.com"

    # Encrypted at rest in SQLite
    stored = get_gmail_token(user_id)
    assert stored is not None
    assert stored["access_token_enc"] != valid_token
    assert valid_token not in stored["access_token_enc"]
    assert gmail_integration.decrypt_token(stored["access_token_enc"]) == valid_token
    assert stored["refresh_token_enc"] == ""

    # Inbox list & scan via GIS token
    sample_eml = (
        b"From: GitHub Billing <billing@github.com>\r\n"
        b"To: gis_user@gmail.com\r\n"
        b"Subject: Monthly GitHub Receipt\r\n"
        b"DKIM-Signature: PASS\r\n"
        b"Authentication-Results: spf=pass dkim=pass dmarc=pass\r\n\r\n"
        b"Your receipt is ready.\r\n"
    )
    with patch("app.list_gmail_messages", new=AsyncMock(return_value=[{
        "id": "gis_msg_1", "subject": "Monthly GitHub Receipt",
        "sender": "billing@github.com", "date": "2026-12-08", "snippet": "Your receipt..."
    }])):
        lres = client.get("/gmail/messages", headers=headers)
        assert lres.status_code == 200
        assert lres.json()["messages"][0]["id"] == "gis_msg_1"

    with patch("app.fetch_raw_gmail_message", new=AsyncMock(return_value=sample_eml)):
        ares = client.post("/gmail/analyze/gis_msg_1", headers=headers)
        assert ares.status_code == 200
        assert ares.json()["risk_level"] == "Low"

    # 5. Token expiry triggers token_expired status and 401 reconnect prompt
    from database import upsert_gmail_token
    upsert_gmail_token(
        user_id=user_id,
        gmail_email="gis_user@gmail.com",
        access_token_enc=gmail_integration.encrypt_token(valid_token),
        refresh_token_enc="",
        scope=gmail_integration.GMAIL_READONLY_SCOPE,
        expires_at=100,  # Already expired
    )
    st_exp = client.get("/gmail/status", headers=headers).json()
    assert st_exp["connected"] is False
    assert st_exp["token_expired"] is True
    assert "expired" in st_exp["message"].lower()

    msg_exp = client.get("/gmail/messages", headers=headers)
    assert msg_exp.status_code == 401
    assert "reconnect" in msg_exp.json()["detail"].lower()


def test_frontend_never_stores_or_logs_gmail_access_token():
    html_path = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "index.html")
    with open(html_path, encoding="utf-8") as f:
        html = f.read()
    assert "localStorage.setItem('gmail" not in html.lower()
    assert "localStorage.setItem(\"gmail" not in html.lower()
    assert "console.log(tokenResponse" not in html
    assert "console.log(accessToken" not in html


# --- 2. QR Code Phishing Detection ---

def test_qr_code_phishing_in_eml_attachment_and_inline_html():
    qr_png = _make_qr_png_bytes("https://paypa1.com/secure-login")

    msg = EmailMessage()
    msg["From"] = "Security Desk <notice@portal-check.xyz>"
    msg["To"] = "employee@company.com"
    msg["Subject"] = "Scan QR Code for Mandatory 2FA Re-enrollment"
    msg["DKIM-Signature"] = "NONE"
    msg.set_content("Please scan the attached QR code to authenticate.")
    msg.add_attachment(qr_png, maintype="image", subtype="png", filename="2fa_qr.png")

    r = client.post("/predict/file", files={"file": ("quishing.eml", io.BytesIO(msg.as_bytes()), "message/rfc822")})
    assert r.status_code == 200
    body = r.json()

    qr_info = body["qr_analysis"]
    assert qr_info["qr_codes_found"] >= 1
    assert qr_info["suspicious_qr_count"] >= 1
    assert "hxxps://paypa1[.]com/secure-login" in qr_info["decoded_items"][0]["payload_defanged"]
    assert body["risk_level"] == "Critical"
    assert any("QR Code Phishing" in i["title"] for i in body["indicators"])

    # Also test inline base64 QR inside HTML email
    b64_qr = base64.b64encode(_make_qr_png_bytes("http://192.168.1.99/steal")).decode("ascii")
    msg2 = EmailMessage()
    msg2["From"] = "Admin <admin@company-update.xyz>"
    msg2["To"] = "user@company.com"
    msg2["Subject"] = "Scan embedded QR"
    msg2["DKIM-Signature"] = "NONE"
    msg2.set_content(f"<html><body><img src='data:image/png;base64,{b64_qr}'/></body></html>", subtype="html")

    r2 = client.post("/analyze/file", files={"file": ("inline_qr.eml", io.BytesIO(msg2.as_bytes()), "message/rfc822")})
    assert r2.status_code == 200
    assert r2.json()["qr_analysis"]["suspicious_qr_count"] >= 1


def test_qr_benign_and_standalone_qr_endpoint():
    clean_qr = _make_qr_png_bytes("https://github.com/features")
    r = client.post("/analyze/qr", files={"file": ("github_qr.png", io.BytesIO(clean_qr), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["qr_codes_found"] == 1
    assert body["suspicious_qr_count"] == 0
    assert body["decoded_items"][0]["payload_defanged"] == "hxxps://github[.]com/features"


# --- 3. Domain Impersonation Detection ---

def test_domain_impersonation_legitimate_vs_suspicious(monkeypatch):
    # Legitimate trusted domain
    legit = domain_impersonation.analyze_domain_impersonation(
        "Visit https://github.com/billing",
        sender_header="GitHub <billing@github.com>",
    )
    assert legit["impersonation_detected"] is False
    assert legit["sender_authenticity_status"] == "trusted_domain"

    # Character substitution (paypa1.com, micros0ft.com)
    sub = domain_impersonation.analyze_domain_impersonation(
        "Login at https://micros0ft.com/auth",
        sender_header="Support <help@paypa1.com>",
    )
    assert sub["impersonation_detected"] is True
    assert any("character_substitution" in f["techniques"] for f in sub["findings"])

    # Misleading subdomain
    subdom = domain_impersonation.analyze_domain_impersonation(
        "Verify at https://paypal.com.verify-account.xyz/login",
        sender_header="Security <sec@paypal.com.verify-account.xyz>",
    )
    assert subdom["impersonation_detected"] is True
    assert any("misleading_subdomain" in f["techniques"] for f in subdom["findings"])

    # Punycode
    puny = domain_impersonation.analyze_domain_impersonation(
        "https://xn--pple-43d.com/signin",
        sender_header="Apple <id@xn--pple-43d.com>",
    )
    assert puny["impersonation_detected"] is True
    assert any("punycode_idn" in f["techniques"] for f in puny["findings"])

    # Display name spoofing
    disp = domain_impersonation.analyze_domain_impersonation(
        "Hello",
        sender_header="Amazon Security <attacker@random-domain.xyz>",
    )
    assert disp["impersonation_detected"] is True
    assert disp["sender_authenticity_status"] == "display_name_spoof"

    # Configurable trusted domains endpoint
    monkeypatch.setenv("TRUSTED_DOMAINS", "myuniversity.edu")
    td_res = client.get("/settings/trusted-domains")
    assert td_res.status_code == 200
    assert "myuniversity.edu" in td_res.json()["trusted_domains"]


# --- 4. Bulk Email Scanning ---

def test_bulk_email_scanning_mixed_batch_and_limits():
    clean_eml = (
        b"From: GitHub <billing@github.com>\n"
        b"To: team@company.com\n"
        b"Subject: Monthly Invoice\n"
        b"DKIM-Signature: PASS\n"
        b"Authentication-Results: spf=pass dkim=pass dmarc=pass\n\n"
        b"Your monthly invoice is ready."
    )
    phish_eml = (
        b"From: PayPal <alert@paypa1.com>\n"
        b"To: team@company.com\n"
        b"Subject: URGENT: Wire $15000 immediately\n"
        b"DKIM-Signature: NONE\n\n"
        b"Verify at http://paypa1.com/login now."
    )
    bad_exe = b"MZ\x90\x00FAKE_EXE"

    r = client.post(
        "/analyze/bulk",
        files=[
            ("files", ("clean.eml", io.BytesIO(clean_eml), "message/rfc822")),
            ("files", ("phish.eml", io.BytesIO(phish_eml), "message/rfc822")),
            ("files", ("malware.exe", io.BytesIO(bad_exe), "application/octet-stream")),
        ],
    )
    assert r.status_code == 200
    body = r.json()
    s = body["summary"]
    assert s["total_files"] == 3
    assert s["succeeded"] == 2
    assert s["failed"] == 1
    assert s["low_count"] == 1
    assert s["critical_count"] == 1
    assert s["impersonation_files"] == 1
    assert body["results"][2]["status"] == "rejected"

    # Enforce > 20 file batch limit
    too_many = [("files", (f"f{i}.txt", io.BytesIO(b"Hello"), "text/plain")) for i in range(21)]
    r_lim = client.post("/analyze/bulk", files=too_many)
    assert r_lim.status_code == 400


# --- 5. Advanced Attachment Analysis (Macro-Enabled Office Document) ---

def test_macro_enabled_xlsm_attachment_detected_without_execution():
    xlsm_buf = io.BytesIO()
    with zipfile.ZipFile(xlsm_buf, "w") as zf:
        zf.writestr("xl/workbook.xml", "<workbook/>")
        zf.writestr("xl/vbaProject.bin", b"FAKE_VBA_MACRO_STREAM")

    msg = EmailMessage()
    msg["From"] = "Accounting <accounts@vendor-billing.xyz>"
    msg["To"] = "cfo@company.com"
    msg["Subject"] = "Q4 Spreadsheet"
    msg["DKIM-Signature"] = "NONE"
    msg.set_content("Please enable macros in the attached spreadsheet.")
    msg.add_attachment(
        xlsm_buf.getvalue(),
        maintype="application",
        subtype="vnd.ms-excel.sheet.macroEnabled.12",
        filename="Q4_Report.xlsm",
    )

    r = client.post("/predict/file", files={"file": ("macro.eml", io.BytesIO(msg.as_bytes()), "message/rfc822")})
    assert r.status_code == 200
    body = r.json()
    att = body["attachments"][0]
    assert att["filename"] == "Q4_Report.xlsm"
    assert att["macro_detected"] is True
    assert att["is_suspicious"] is True
    assert att["executed"] is False
    assert "clamav_status" in att


# --- 6 & 7. Explainable Threat Report & Downloadable PDF Security Report ---

def test_explainable_report_and_pdf_generation():
    secret_body_marker = "CONFIDENTIAL_PAYROLL_TOKEN_987654"
    eml_bytes = (
        f"From: PayPal <alert@paypa1.com>\n"
        f"To: victim@company.com\n"
        f"Subject: Urgent Security Alert\n"
        f"DKIM-Signature: NONE\n\n"
        f"Verify at http://paypa1.com/login. {secret_body_marker}\n"
    ).encode("utf-8")

    r = client.post("/predict/file", files={"file": ("report_test.eml", io.BytesIO(eml_bytes), "message/rfc822")})
    assert r.status_code == 200
    body = r.json()

    assert 0 <= body["risk_score"] <= 100
    assert body["risk_score"] >= 75
    rb = body["report_breakdown"]
    assert rb["overall_classification"] == body["verdict"]
    assert rb["ml_prediction"] == "Spam / Phishing"
    assert "sender_authenticity" in rb
    assert "url_analysis" in rb
    assert "qr_code_analysis" in rb
    assert "attachment_analysis" in rb
    assert "auth_findings" in rb
    assert len(rb["classification_reasons"]) > 0

    scan_id = body["scan_id"]
    pdf_res = client.get(f"/reports/{scan_id}/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")
    assert len(pdf_res.content) > 1000
    # Ensure raw email body sensitive token is omitted from PDF summary
    assert secret_body_marker.encode("ascii") not in pdf_res.content
