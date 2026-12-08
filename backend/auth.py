import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Dict, Optional, Tuple, Any

import httpx

SECRET_KEY = os.environ.get("MAILSHIELD_SECRET_KEY", "mailshield-ai-cybersecurity-secret-key-2026")
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.environ.get(
    "GOOGLE_REDIRECT_URI",
    f"http://127.0.0.1:{os.environ.get('MAILSHIELD_BACKEND_PORT', '8001')}/auth/google/callback",
)


def hash_password(password: str) -> Tuple[str, str]:
    """Generates cryptographic salt and PBKDF2-HMAC-SHA256 hash."""
    salt = secrets.token_bytes(16)
    salt_hex = salt.hex()
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        120000
    )
    return pwd_hash.hex(), salt_hex


def verify_password(password: str, password_hash: str, salt_hex: str) -> bool:
    """Verifies a password against the stored hash and salt."""
    try:
        salt = bytes.fromhex(salt_hex)
        computed_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            120000
        )
        return hmac.compare_digest(computed_hash.hex(), password_hash)
    except Exception:
        return False


def _b64_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64_decode(data: str) -> bytes:
    padding = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_jwt_token(payload: Dict[str, Any], expires_seconds: int = 86400 * 7) -> str:
    """Creates an HMAC-SHA256 signed JWT token."""
    header = {"alg": "HS256", "typ": "JWT"}
    body = {
        **payload,
        "exp": int(time.time()) + expires_seconds,
        "iat": int(time.time())
    }
    
    header_b64 = _b64_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64_encode(json.dumps(body, separators=(",", ":")).encode("utf-8"))
    
    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
    signature = hmac.new(SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64_encode(signature)
    
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def decode_jwt_token(token: str) -> Optional[Dict[str, Any]]:
    """Decodes and validates an HMAC-SHA256 signed JWT token."""
    try:
        parts = token.strip().split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        
        signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
        expected_sig = hmac.new(SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64_decode(sig_b64)
        
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None
        
        payload_bytes = _b64_decode(payload_b64)
        payload = json.loads(payload_bytes.decode("utf-8"))
        
        # Expiration check
        if payload.get("exp") and time.time() > payload["exp"]:
            return None
        
        return payload
    except Exception:
        return None


def get_google_client_id() -> str:
    """Returns configured Google OAuth Client ID if valid, else empty string."""
    cid = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    if not cid or cid.startswith("YOUR_"):
        return ""
    return cid


def is_google_client_id_configured() -> bool:
    """Checks if GOOGLE_CLIENT_ID is configured (sufficient for GIS Client-ID-only flow)."""
    return bool(get_google_client_id())


def is_google_oauth_configured() -> bool:
    """Checks if both GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET are configured (server-side code flow)."""
    cid = get_google_client_id()
    sec = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    return bool(cid and sec and not sec.startswith("YOUR_"))


def get_google_oauth_info() -> Dict[str, Any]:
    client_id = get_google_client_id()
    has_client_id = bool(client_id)
    has_secret = is_google_oauth_configured()
    auth_mode = "auth_code" if has_secret else ("gis_token" if has_client_id else "unconfigured")
    return {
        "configured": has_client_id,
        "auth_mode": auth_mode,
        "client_id": client_id if has_client_id else None,
        "message": (
            "Google Sign-In is ready."
            if has_client_id
            else (
                "Google Sign-In is not configured on this server. "
                "To enable Google Sign-In, set the GOOGLE_CLIENT_ID environment variable in your backend environment."
            )
        ),
    }


GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"


async def verify_google_signin_token(
    *,
    access_token: Optional[str] = None,
    credential: Optional[str] = None,
) -> Dict[str, str]:
    """
    Verifies a Google Identity Services Sign-In token (OAuth2 access token or ID token JWT)
    against Google's tokeninfo endpoint without requiring a Client Secret.
    Validates audience (`aud`/`azp` == GOOGLE_CLIENT_ID), expiry, and verified email.
    """
    client_id = get_google_client_id()
    if not client_id:
        raise RuntimeError("Google Sign-In is not configured on this server.")

    tok = (access_token or "").strip()
    cred = (credential or "").strip()

    async with httpx.AsyncClient(timeout=15.0) as client:
        # Support OAuth2 access token from GIS initTokenClient (preferred)
        if tok or (cred and cred.count(".") != 2):
            raw_token = tok or cred
            if len(raw_token) < 16 or len(raw_token) > 4096:
                raise ValueError("Invalid Google access token.")

            info_resp = await client.get(GOOGLE_TOKENINFO_URL, params={"access_token": raw_token})
            if info_resp.status_code != 200:
                raise ValueError("Google rejected the access token or it has expired.")
            info = info_resp.json()

            aud = (info.get("aud") or "").strip()
            azp = (info.get("azp") or "").strip()
            if client_id not in (aud, azp):
                raise ValueError("Google token audience mismatch.")

            try:
                expires_in = int(info.get("expires_in", 0))
            except (TypeError, ValueError):
                expires_in = 0
            if expires_in <= 0:
                raise ValueError("Google access token has expired.")

            prof_resp = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {raw_token}"},
            )
            if prof_resp.status_code != 200:
                raise ValueError("Unable to retrieve Google user profile.")
            prof = prof_resp.json()

            email = (prof.get("email") or info.get("email") or "").strip().lower()
            email_verified = prof.get("email_verified", info.get("email_verified", False))
            if str(email_verified).lower() not in ("true", "1") and email_verified is not True:
                raise ValueError("Google account email is not verified.")
            if not email or "@" not in email:
                raise ValueError("Google profile did not include a valid email address.")

            full_name = (prof.get("name") or email.split("@")[0]).strip()
            return {"email": email, "full_name": full_name}

        # Fallback: support GIS ID token JWT (credential)
        if not cred or len(cred) > 8192:
            raise ValueError("Missing Google Sign-In credential.")

        info_resp = await client.get(GOOGLE_TOKENINFO_URL, params={"id_token": cred})
        if info_resp.status_code != 200:
            raise ValueError("Invalid or expired Google Sign-In credential.")
        info = info_resp.json()

        aud = (info.get("aud") or "").strip()
        azp = (info.get("azp") or "").strip()
        if client_id not in (aud, azp):
            raise ValueError("Google credential audience mismatch.")

        iss = (info.get("iss") or "").strip()
        if iss and iss not in ("accounts.google.com", "https://accounts.google.com"):
            raise ValueError("Invalid Google credential issuer.")

        if info.get("exp"):
            try:
                if int(info["exp"]) <= int(time.time()):
                    raise ValueError("Google credential has expired.")
            except (TypeError, ValueError):
                raise ValueError("Invalid Google credential expiration.")

        if str(info.get("email_verified", "")).lower() not in ("true", "1"):
            raise ValueError("Google account email is not verified.")

        email = (info.get("email") or "").strip().lower()
        if not email or "@" not in email:
            raise ValueError("Google credential did not include a valid email.")

        full_name = (info.get("name") or email.split("@")[0]).strip()
        return {"email": email, "full_name": full_name}
