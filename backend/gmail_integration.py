"""
MailShield AI — Gmail Read-Only OAuth 2.0 Integration Module.

Provides:
- Google OAuth 2.0 Authorization Code flow requesting ONLY read-only Gmail access
  (`https://www.googleapis.com/auth/gmail.readonly`).
- HMAC-signed CSRF state tokens binding OAuth callbacks to authenticated users.
- Fernet symmetric encryption (AES-128-CBC + HMAC-SHA256) for storing OAuth
  access and refresh tokens securely at rest in SQLite.
- Listing recent inbox emails (metadata only) and fetching raw RFC 822 email
  bytes (`format=raw`) for sandboxed threat analysis without opening links or
  executing attachments.
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import httpx
from cryptography.fernet import Fernet

from auth import (
    SECRET_KEY,
    get_google_client_id,
    is_google_client_id_configured,
    is_google_oauth_configured,
)
from database import (
    delete_gmail_token,
    get_gmail_token,
    upsert_gmail_token,
)
from security import log_security_event


GMAIL_READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_TOKENINFO_ENDPOINT = "https://oauth2.googleapis.com/tokeninfo"
GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"


def get_gmail_redirect_uri() -> str:
    default_port = os.environ.get("MAILSHIELD_BACKEND_PORT", "8001").strip()
    return os.environ.get("GMAIL_REDIRECT_URI", f"http://127.0.0.1:{default_port}/gmail/callback").strip()


def _get_fernet() -> Fernet:
    """Derives a deterministic Fernet encryption key from MAILSHIELD_TOKEN_KEY or SECRET_KEY."""
    raw_secret = os.environ.get("MAILSHIELD_TOKEN_KEY", SECRET_KEY)
    digest = hashlib.sha256(f"mailshield-gmail-fernet:{raw_secret}".encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_token(plain_token: str) -> str:
    if not plain_token:
        return ""
    return _get_fernet().encrypt(plain_token.encode("utf-8")).decode("utf-8")


def decrypt_token(cipher_token: str) -> str:
    if not cipher_token:
        return ""
    return _get_fernet().decrypt(cipher_token.encode("utf-8")).decode("utf-8")


def create_oauth_state(user_id: int) -> str:
    """Creates an HMAC-SHA256 signed OAuth state token bound to user_id."""
    payload = {
        "uid": user_id,
        "nonce": secrets.token_hex(12),
        "exp": int(time.time()) + 600,  # 10 minutes
    }
    raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("utf-8").rstrip("=")
    sig = hmac.new(SECRET_KEY.encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_oauth_state(state: str) -> Optional[int]:
    """Verifies HMAC-signed OAuth state and returns user_id if valid and unexpired."""
    try:
        raw, sig = state.split(".", 1)
        expected = hmac.new(SECRET_KEY.encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig):
            return None
        padded = raw + "=" * ((4 - len(raw) % 4) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if payload.get("exp", 0) < time.time():
            return None
        return int(payload["uid"])
    except Exception:
        return None


def get_gmail_status(user_id: Optional[int]) -> Dict[str, Any]:
    """Returns Gmail OAuth configuration (GIS Client-ID-only or Auth-Code) and user connection status."""
    client_id = get_google_client_id()
    has_client_id = is_google_client_id_configured()
    has_secret = is_google_oauth_configured()
    auth_mode = "auth_code" if has_secret else ("gis_token" if has_client_id else "unconfigured")

    token_row = get_gmail_token(user_id) if (has_client_id and user_id) else None
    now = int(time.time())
    token_expired = False
    connected = False

    if token_row is not None:
        exp_at = int(token_row.get("expires_at") or 0)
        has_refresh = bool(token_row.get("refresh_token_enc"))
        if exp_at <= now + 30 and not has_refresh:
            token_expired = True
            connected = False
        else:
            connected = True

    if not has_client_id:
        msg = (
            "Gmail OAuth 2.0 is awaiting configuration: set GOOGLE_CLIENT_ID in your backend "
            "environment for Google Identity Services (Client-ID-only read-only Gmail access)."
        )
    elif token_expired:
        msg = (
            f"Gmail session for {token_row.get('gmail_email', 'your account')} expired. "
            "Click 'Reconnect Gmail (Read-Only)' to authorize a new session."
        )
    elif connected:
        msg = f"Connected to Gmail ({token_row.get('gmail_email', 'account')}) with read-only scope."
    elif auth_mode == "gis_token":
        msg = (
            "Google Identity Services (Client-ID-only) is configured. "
            "Click 'Connect Gmail (Read-Only)' to authorize inbox scanning."
        )
    else:
        msg = "Google OAuth credentials are configured. Click 'Connect Gmail (Read-Only)' to authorize inbox scanning."

    return {
        "configured": has_client_id,
        "auth_mode": auth_mode,
        "client_id": client_id if has_client_id else None,
        "connected": connected,
        "token_expired": token_expired,
        "gmail_email": token_row.get("gmail_email") if (token_row and (connected or token_expired)) else None,
        "scope": GMAIL_READONLY_SCOPE,
        "redirect_uri": get_gmail_redirect_uri(),
        "message": msg,
    }


def build_gmail_auth_url(user_id: int) -> str:
    """Builds the Google OAuth 2.0 read-only consent URL."""
    if not is_google_oauth_configured():
        raise RuntimeError("Google OAuth is not configured on this server.")

    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    state = create_oauth_state(user_id)
    params = {
        "client_id": client_id,
        "redirect_uri": get_gmail_redirect_uri(),
        "response_type": "code",
        "scope": GMAIL_READONLY_SCOPE,
        "access_type": "offline",
        "include_granted_scopes": "true",
        "prompt": "consent",
        "state": state,
    }
    return f"{GOOGLE_AUTH_ENDPOINT}?{urlencode(params)}"


async def exchange_code_and_store_tokens(code: str, state: str) -> Dict[str, Any]:
    """Exchanges OAuth authorization code for tokens, fetches Gmail email, and stores encrypted."""
    user_id = verify_oauth_state(state)
    if user_id is None:
        log_security_event("GMAIL_INVALID_STATE", "WARN", "Rejected Gmail OAuth callback with invalid/expired state")
        raise ValueError("Invalid or expired OAuth state token.")

    if not is_google_oauth_configured():
        raise RuntimeError("Google OAuth credentials are not configured.")

    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()

    async with httpx.AsyncClient(timeout=15.0) as client:
        token_resp = await client.post(
            GOOGLE_TOKEN_ENDPOINT,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": get_gmail_redirect_uri(),
                "grant_type": "authorization_code",
            },
        )
        if token_resp.status_code != 200:
            log_security_event("GMAIL_TOKEN_EXCHANGE_FAILED", "WARN", f"OAuth token exchange status {token_resp.status_code}")
            raise ValueError("Failed to exchange Gmail authorization code.")

        tok = token_resp.json()
        access_token = tok.get("access_token", "")
        refresh_token = tok.get("refresh_token", "")
        expires_in = int(tok.get("expires_in", 3600))
        scope = tok.get("scope", GMAIL_READONLY_SCOPE)

        if not access_token:
            raise ValueError("OAuth response did not contain an access token.")

        # Fetch connected Gmail address using read-only profile endpoint
        prof_resp = await client.get(
            f"{GMAIL_API_BASE}/profile",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        gmail_email = ""
        if prof_resp.status_code == 200:
            gmail_email = prof_resp.json().get("emailAddress", "")

    upsert_gmail_token(
        user_id=user_id,
        gmail_email=gmail_email,
        access_token_enc=encrypt_token(access_token),
        refresh_token_enc=encrypt_token(refresh_token) if refresh_token else "",
        scope=scope,
        expires_at=int(time.time()) + expires_in,
    )
    log_security_event("GMAIL_CONNECTED", "INFO", f"User {user_id} connected Gmail read-only account")
    return {"user_id": user_id, "gmail_email": gmail_email, "scope": scope}


async def verify_and_store_gis_token(user_id: int, access_token: str) -> Dict[str, Any]:
    """
    Verifies a Google Identity Services (GIS) access token via Google's tokeninfo endpoint:
    1. Confirms token is active and unexpired.
    2. Confirms audience (`aud` or `azp`) matches configured GOOGLE_CLIENT_ID.
    3. Confirms `https://www.googleapis.com/auth/gmail.readonly` scope was granted.
    4. Fetches user's Gmail email via read-only profile endpoint and stores encrypted token.
    Never logs the raw access token.
    """
    client_id = get_google_client_id()
    if not client_id:
        raise RuntimeError("GOOGLE_CLIENT_ID is not configured on this server.")

    token_clean = (access_token or "").strip()
    if not token_clean or len(token_clean) < 16 or len(token_clean) > 4096:
        raise ValueError("Invalid Gmail access token format.")

    async with httpx.AsyncClient(timeout=15.0) as client:
        info_resp = await client.get(
            GOOGLE_TOKENINFO_ENDPOINT,
            params={"access_token": token_clean},
        )
        if info_resp.status_code != 200:
            log_security_event("GMAIL_GIS_TOKEN_INVALID", "WARN", f"Google tokeninfo rejected token (status {info_resp.status_code})")
            raise ValueError("Google rejected the access token or the token has expired.")

        info = info_resp.json()

        # Verify audience / authorized party matches our Client ID
        aud = (info.get("aud") or "").strip()
        azp = (info.get("azp") or "").strip()
        if client_id not in (aud, azp):
            log_security_event("GMAIL_INVALID_AUDIENCE", "WARN", f"Rejected GIS token with mismatched audience for user {user_id}")
            raise ValueError("Token audience mismatch: access token was not issued for this application's Google Client ID.")

        # Verify read-only Gmail scope was granted
        granted_scopes = set((info.get("scope") or "").split())
        if GMAIL_READONLY_SCOPE not in granted_scopes:
            log_security_event("GMAIL_MISSING_SCOPE", "WARN", f"Rejected GIS token missing gmail.readonly scope for user {user_id}")
            raise ValueError("Required read-only Gmail permission (gmail.readonly) was not granted.")

        # Verify token has positive remaining lifetime
        try:
            expires_in = int(info.get("expires_in", 0))
        except (TypeError, ValueError):
            expires_in = 0
        if expires_in <= 0:
            raise ValueError("Gmail access token is already expired.")

        # Fetch Gmail address via read-only profile API
        prof_resp = await client.get(
            f"{GMAIL_API_BASE}/profile",
            headers={"Authorization": f"Bearer {token_clean}"},
        )
        if prof_resp.status_code != 200:
            raise ValueError("Unable to verify Gmail profile with the provided access token.")
        gmail_email = prof_resp.json().get("emailAddress", "") or info.get("email", "")

    upsert_gmail_token(
        user_id=user_id,
        gmail_email=gmail_email,
        access_token_enc=encrypt_token(token_clean),
        refresh_token_enc="",
        scope=GMAIL_READONLY_SCOPE,
        expires_at=int(time.time()) + expires_in,
    )
    log_security_event("GMAIL_GIS_CONNECTED", "INFO", f"User {user_id} connected Gmail via GIS Client-ID-only read-only flow")
    return {
        "connected": True,
        "gmail_email": gmail_email,
        "scope": GMAIL_READONLY_SCOPE,
        "expires_in": expires_in,
    }


async def _get_valid_access_token(user_id: int) -> str:
    """Retrieves decrypted Gmail access token, refreshing if supported or signalling expiry."""
    row = get_gmail_token(user_id)
    if not row:
        raise ValueError("Gmail account is not connected for this user.")

    access_token = decrypt_token(row["access_token_enc"])
    refresh_token = decrypt_token(row["refresh_token_enc"]) if row.get("refresh_token_enc") else ""
    expires_at = int(row.get("expires_at") or 0)

    if expires_at > int(time.time()) + 30:
        return access_token

    if not refresh_token or not is_google_oauth_configured():
        log_security_event("GMAIL_TOKEN_EXPIRED", "INFO", f"Gmail GIS token expired for user {user_id}")
        raise ValueError("Gmail access token has expired. Please reconnect Gmail to authorize a new read-only session.")

    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            GOOGLE_TOKEN_ENDPOINT,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
        )
        if resp.status_code == 200:
            data = resp.json()
            new_access = data.get("access_token", "")
            new_exp = int(time.time()) + int(data.get("expires_in", 3600))
            if new_access:
                upsert_gmail_token(
                    user_id=user_id,
                    gmail_email=row.get("gmail_email", ""),
                    access_token_enc=encrypt_token(new_access),
                    refresh_token_enc=row["access_token_enc"] if not row.get("refresh_token_enc") else row["refresh_token_enc"],
                    scope=row.get("scope", GMAIL_READONLY_SCOPE),
                    expires_at=new_exp,
                )
                return new_access

    return access_token


async def list_gmail_messages(user_id: int, max_results: int = 12, query: str = "") -> List[Dict[str, Any]]:
    """Lists recent Gmail messages (metadata headers & snippet only, never opening links)."""
    max_results = max(1, min(int(max_results), 25))
    access_token = await _get_valid_access_token(user_id)
    headers = {"Authorization": f"Bearer {access_token}"}

    params: Dict[str, Any] = {"maxResults": max_results}
    if query and query.strip():
        params["q"] = query.strip()[:120]

    async with httpx.AsyncClient(timeout=15.0) as client:
        list_resp = await client.get(f"{GMAIL_API_BASE}/messages", headers=headers, params=params)
        if list_resp.status_code == 401:
            delete_gmail_token(user_id)
            raise ValueError("Gmail authorization expired or revoked. Please reconnect Gmail.")
        if list_resp.status_code != 200:
            raise ValueError(f"Failed to list Gmail messages (status {list_resp.status_code}).")

        msg_refs = list_resp.json().get("messages", [])
        summaries: List[Dict[str, Any]] = []
        for ref in msg_refs:
            mid = ref.get("id")
            if not mid:
                continue
            detail_resp = await client.get(
                f"{GMAIL_API_BASE}/messages/{mid}",
                headers=headers,
                params=[
                    ("format", "metadata"),
                    ("metadataHeaders", "Subject"),
                    ("metadataHeaders", "From"),
                    ("metadataHeaders", "To"),
                    ("metadataHeaders", "Date"),
                ],
            )
            if detail_resp.status_code != 200:
                continue
            mdata = detail_resp.json()
            hdr_list = mdata.get("payload", {}).get("headers", [])
            hdr_map = {h.get("name", "").lower(): h.get("value", "") for h in hdr_list}
            summaries.append({
                "id": mid,
                "thread_id": mdata.get("threadId", ""),
                "subject": hdr_map.get("subject", "(No Subject)"),
                "sender": hdr_map.get("from", "(Unknown Sender)"),
                "recipient": hdr_map.get("to", ""),
                "date": hdr_map.get("date", ""),
                "snippet": mdata.get("snippet", ""),
            })
        return summaries


async def fetch_raw_gmail_message(user_id: int, message_id: str) -> bytes:
    """
    Fetches raw RFC 822 email bytes (`format=raw`) for a single Gmail message ID.
    Never executes attachments or follows external URLs.
    """
    if not message_id or not message_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid Gmail message ID.")

    access_token = await _get_valid_access_token(user_id)
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(
            f"{GMAIL_API_BASE}/messages/{message_id}",
            headers={"Authorization": f"Bearer {access_token}"},
            params={"format": "raw"},
        )
        if resp.status_code == 401:
            delete_gmail_token(user_id)
            raise ValueError("Gmail authorization expired or revoked. Please reconnect Gmail.")
        if resp.status_code != 200:
            raise ValueError(f"Unable to retrieve Gmail message '{message_id}'.")

        raw_b64 = resp.json().get("raw", "")
        if not raw_b64:
            raise ValueError("Gmail message returned empty raw content.")

        padded = raw_b64 + "=" * ((4 - len(raw_b64) % 4) % 4)
        return base64.urlsafe_b64decode(padded)


def disconnect_gmail(user_id: int) -> None:
    delete_gmail_token(user_id)
    log_security_event("GMAIL_DISCONNECTED", "INFO", f"User {user_id} disconnected Gmail account")
