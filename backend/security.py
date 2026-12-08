"""
MailShield AI — Secure Email Upload, Isolation, Sanitization & Malware Protection Layer.

Provides defense-in-depth protections:
1. Strict file signature (magic bytes), extension, content, and size validation.
2. Isolated temporary sandbox processing with strict resource limits and timeouts.
3. Safe RFC 822 / MIME parsing with bounded recursion depth and part counts (never executes content).
4. Strict allowlist HTML sanitization and automatic blocking of remote images, scripts, and external resources.
5. Suspicious URL detection and safe URL defanging (hxxp://, [.], [@]).
6. Non-executable attachment extraction and in-memory archive inspection (zip-slip, zip-bomb, nested executables).
7. Optional ClamAV antivirus integration (clamd INSTREAM socket or clamscan CLI) with clear unavailable handling.
8. Path traversal, null-byte, and malicious filename prevention.
9. Structured security event logging and safe error reporting.
"""
import concurrent.futures
import email
from email import policy
from email.message import Message
import hashlib
from html import escape as html_escape
from html.parser import HTMLParser
import io
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import shutil
import socket
import struct
import subprocess
import tarfile
import tempfile
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Tuple


# --- Resource Limits & Security Constants ---

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
UPLOAD_CHUNK_SIZE = 64 * 1024  # 64 KB bounded streaming reads
MAX_TEXT_CHARS = 500_000
MAX_MIME_PARTS = 50
MAX_MIME_DEPTH = 10
MAX_ATTACHMENTS = 25
MAX_ARCHIVE_ENTRIES = 100
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_ARCHIVE_RATIO = 100
PROCESSING_TIMEOUT_SECONDS = 10.0

ALLOWED_UPLOAD_EXTENSIONS = {".eml", ".txt"}

DANGEROUS_EXTENSIONS = {
    ".exe", ".bat", ".cmd", ".ps1", ".psm1", ".psd1", ".vbs", ".vbe",
    ".js", ".jse", ".wsf", ".wsh", ".scr", ".pif", ".msi", ".msp",
    ".dll", ".com", ".cpl", ".hta", ".jar", ".lnk", ".iso", ".img",
    ".vhd", ".vhdx", ".docm", ".xlsm", ".pptm", ".dotm", ".xltm",
    ".potm", ".reg", ".sh", ".bash", ".zsh", ".elf", ".apk", ".dmg",
    ".app", ".action", ".workflow", ".inf", ".sct", ".chm",
}

ARCHIVE_EXTENSIONS = {".zip", ".rar", ".7z", ".tar", ".gz", ".tgz", ".bz2"}

# Magic-byte signatures that must NEVER be accepted as .eml or .txt uploads
DISALLOWED_MAGIC_SIGNATURES: List[Tuple[bytes, str]] = [
    (b"MZ", "Windows PE/MZ executable"),
    (b"\x7fELF", "Linux ELF executable"),
    (b"\xfe\xed\xfa\xce", "Mach-O 32-bit binary"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit binary"),
    (b"\xcf\xfa\xed\xfe", "Mach-O reverse-endian binary"),
    (b"\xca\xfe\xba\xbe", "Java class / Mach-O universal binary"),
    (b"PK\x03\x04", "ZIP / Office OpenXML / JAR archive"),
    (b"PK\x05\x06", "Empty ZIP archive"),
    (b"Rar!\x1a\x07", "RAR archive"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"\x1f\x8b\x08", "GZIP archive"),
    (b"%PDF-", "PDF document"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "Microsoft OLE2 / Macro-capable compound document"),
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"GIF87a", "GIF image"),
    (b"GIF89a", "GIF image"),
    (b"SQLite format 3\x00", "SQLite database"),
]

EICAR_SIGNATURE = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"

STANDARD_EMAIL_HEADERS = {
    "from", "to", "cc", "bcc", "subject", "date", "mime-version",
    "content-type", "received", "return-path", "message-id",
    "reply-to", "dkim-signature", "authentication-results", "delivered-to",
    "x-mailer", "sender",
}


# --- Security Event Logger ---

LOG_PATH = os.path.join(os.path.dirname(__file__), "security_events.log")


def _configure_security_logger() -> logging.Logger:
    logger = logging.getLogger("mailshield.security")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s - %(message)s"
        )
        try:
            file_handler = RotatingFileHandler(
                LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception:
            pass
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


security_logger = _configure_security_logger()


def _sanitize_log_value(val: Any) -> str:
    return str(val).replace("\r", " ").replace("\n", " ")[:300]


def log_security_event(
    event_type: str,
    severity: str,
    detail: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Logs a security event with newline neutralization to prevent log injection."""
    safe_event = _sanitize_log_value(event_type)
    safe_detail = _sanitize_log_value(detail)
    meta_str = ""
    if metadata:
        clean_meta = {k: _sanitize_log_value(v) for k, v in metadata.items()}
        meta_str = f" | meta={clean_meta}"
    msg = f"[{safe_event}] {safe_detail}{meta_str}"
    sev = severity.upper()
    if sev in ("CRITICAL", "ERROR"):
        security_logger.error(msg)
    elif sev == "WARN":
        security_logger.warning(msg)
    else:
        security_logger.info(msg)


# --- Custom Exceptions ---

class SecurityValidationError(Exception):
    """Raised when an uploaded file fails security validation."""

    def __init__(self, message: str, status_code: int = 400, event_type: str = "UPLOAD_REJECTED"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.event_type = event_type


class SandboxTimeoutError(Exception):
    """Raised when email sandbox processing exceeds the allowed timeout."""


# --- Filename & Path Traversal Defense ---

def sanitize_filename(filename: str, fallback: str = "attachment.bin") -> Tuple[str, bool]:
    """
    Sanitizes an untrusted filename, stripping path traversal, null bytes,
    and unsafe characters. Never allows directory escapes.

    Returns:
        (sanitized_name, suspicious_filename_flag)
    """
    if not filename:
        return fallback, False

    suspicious = False
    raw = str(filename)

    if "\x00" in raw or ".." in raw or "/" in raw or "\\" in raw or ":" in raw:
        suspicious = True
    if "%2e" in raw.lower() or "%2f" in raw.lower() or "%5c" in raw.lower():
        suspicious = True

    cleaned = raw.replace("\x00", "")
    cleaned = cleaned.replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", cleaned).strip(". ")

    if not cleaned or cleaned in (".", ".."):
        cleaned = fallback
        suspicious = True

    if len(cleaned) > 128:
        base, ext = os.path.splitext(cleaned)
        cleaned = base[: 128 - len(ext)] + ext

    return cleaned, suspicious


def validate_upload_filename(filename: Optional[str]) -> Tuple[str, str, List[str]]:
    """
    Validates an uploaded file's name and extension.
    Rejects null bytes, path traversal sequences, and unsupported file types.
    Returns (safe_filename, extension, warnings).
    """
    if not filename or not filename.strip():
        raise SecurityValidationError(
            "Missing filename. Please upload a valid .eml or .txt file.",
            status_code=400,
            event_type="INVALID_FILENAME",
        )

    raw_name = filename.strip()
    if "\x00" in raw_name:
        log_security_event("NULL_BYTE_FILENAME", "WARN", "Rejected upload with null byte in filename", {"filename": raw_name})
        raise SecurityValidationError(
            "Invalid filename: null bytes are not permitted.",
            status_code=400,
            event_type="NULL_BYTE_FILENAME",
        )

    lower_raw = raw_name.lower()
    if ".." in raw_name or "/" in raw_name or "\\" in raw_name or "%2e%2e" in lower_raw:
        log_security_event("PATH_TRAVERSAL_FILENAME", "WARN", "Rejected upload with path traversal sequence", {"filename": raw_name})
        raise SecurityValidationError(
            "Invalid filename: path traversal characters are not allowed.",
            status_code=400,
            event_type="PATH_TRAVERSAL_FILENAME",
        )

    safe_name, _ = sanitize_filename(raw_name, fallback="upload.txt")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        log_security_event("UNSUPPORTED_FILE_TYPE", "WARN", "Rejected unsupported extension", {"filename": safe_name, "ext": ext})
        raise SecurityValidationError(
            "Unsupported file type. Please upload a .eml or .txt file.",
            status_code=400,
            event_type="UNSUPPORTED_FILE_TYPE",
        )

    warnings: List[str] = []
    stem = os.path.splitext(safe_name)[0]
    inner_ext = os.path.splitext(stem)[1].lower()
    if inner_ext in DANGEROUS_EXTENSIONS or inner_ext in ARCHIVE_EXTENSIONS:
        msg = f"Suspicious double file extension detected in uploaded filename: '{safe_name}'."
        warnings.append(msg)
        log_security_event("DOUBLE_EXTENSION_UPLOAD", "WARN", msg, {"filename": safe_name})

    return safe_name, ext, warnings


def validate_file_bytes(content_bytes: bytes, ext: str, filename: str) -> Dict[str, Any]:
    """
    Validates file size, magic bytes / file signatures, text integrity,
    and RFC 822 email structure (for .eml).
    """
    size = len(content_bytes)
    if size == 0:
        log_security_event("EMPTY_FILE_UPLOAD", "WARN", "Rejected empty upload", {"filename": filename})
        raise SecurityValidationError(
            "Uploaded file is empty.",
            status_code=400,
            event_type="EMPTY_FILE_UPLOAD",
        )

    if size > MAX_FILE_SIZE_BYTES:
        log_security_event("OVERSIZED_UPLOAD", "WARN", "Rejected oversized file upload", {"filename": filename, "size": size})
        raise SecurityValidationError(
            f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)}MB.",
            status_code=413,
            event_type="OVERSIZED_UPLOAD",
        )

    stripped_leading = content_bytes.lstrip()
    for sig, sig_desc in DISALLOWED_MAGIC_SIGNATURES:
        if content_bytes.startswith(sig) or stripped_leading.startswith(sig):
            log_security_event(
                "SIGNATURE_MISMATCH",
                "WARN",
                f"Blocked spoofed {ext} upload matching {sig_desc}",
                {"filename": filename},
            )
            raise SecurityValidationError(
                f"File signature validation failed: detected {sig_desc} disguised as {ext}.",
                status_code=400,
                event_type="SIGNATURE_MISMATCH",
            )

    if b"\x00" in content_bytes:
        log_security_event("BINARY_CONTENT_REJECTED", "WARN", "Rejected upload containing binary null bytes", {"filename": filename})
        raise SecurityValidationError(
            "Invalid file content: binary null bytes are not allowed in .eml or .txt files.",
            status_code=400,
            event_type="BINARY_CONTENT_REJECTED",
        )

    try:
        decoded_sample = content_bytes[:65536].decode("utf-8")
    except UnicodeDecodeError:
        try:
            decoded_sample = content_bytes[:65536].decode("latin-1")
        except Exception:
            raise SecurityValidationError(
                "Unable to decode file as readable text.",
                status_code=400,
                event_type="UNDECODABLE_CONTENT",
            )

    if decoded_sample:
        control_chars = sum(
            1 for ch in decoded_sample
            if ord(ch) < 32 and ch not in ("\r", "\n", "\t")
        )
        if (control_chars / len(decoded_sample)) > 0.05:
            log_security_event("BINARY_RATIO_EXCEEDED", "WARN", "Excessive non-printable control characters", {"filename": filename})
            raise SecurityValidationError(
                "Invalid file content: file appears to contain binary or non-text data.",
                status_code=400,
                event_type="BINARY_RATIO_EXCEEDED",
            )

    if ext == ".eml":
        try:
            msg = email.message_from_bytes(content_bytes, policy=policy.default)
        except Exception:
            raise SecurityValidationError(
                "Malformed .eml file: failed RFC 822 parsing.",
                status_code=400,
                event_type="MALFORMED_EML",
            )
        header_keys = {k.lower() for k in msg.keys()}
        if not header_keys or not (header_keys & STANDARD_EMAIL_HEADERS):
            log_security_event("INVALID_EML_HEADERS", "WARN", "Rejected .eml lacking valid RFC 822 headers", {"filename": filename})
            raise SecurityValidationError(
                "Invalid .eml file: missing valid RFC 822 email headers (e.g., From, Subject, Date, Content-Type).",
                status_code=400,
                event_type="INVALID_EML_HEADERS",
            )

    sha256_hash = hashlib.sha256(content_bytes).hexdigest()
    return {
        "filename": filename,
        "extension": ext,
        "size_bytes": size,
        "sha256": sha256_hash,
        "signature_verified": True,
    }


# --- URL Detection & Defanging ---

URL_EXTRACT_RE = re.compile(
    r"(?:https?|ftp|javascript|vbscript|data)://[^\s\"'<>()]+|(?:javascript|vbscript|data):[^\s\"'<>]+",
    re.I,
)
SUSPICIOUS_TLD_RE = re.compile(
    r"\.(xyz|top|info|click|country|gq|tk|cf|ga|ml|work|buzz|club|zip|mov|ru|su|pw|cc)\b",
    re.I,
)
SUSPICIOUS_DOMAIN_RE = re.compile(
    r"(verify|secure|login|signin|billing|session|account|update|support|admin|wallet|paypal|banking|password|credential)-?[a-z0-9.-]*\.(net|com|xyz|top|info|org|io)",
    re.I,
)
IP_URL_RE = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}(?:[:/]|$)", re.I)
SHORTENER_RE = re.compile(r"https?://(?:www\.)?(bit\.ly|tinyurl\.com|t\.co|goo\.gl|ow\.ly|is\.gd|rb\.gy|cutt\.ly)/", re.I)
PUNYCODE_RE = re.compile(r"https?://[^/]*xn--", re.I)
USERINFO_OBFUSCATION_RE = re.compile(r"https?://[^/\s]+@[^/\s]+", re.I)
EXECUTABLE_URL_RE = re.compile(r"\.(exe|bat|cmd|ps1|vbs|js|scr|msi|dll|hta|jar|docm|xlsm|zip|rar|7z)(?:$|[?#])", re.I)


def defang_url(url: str) -> str:
    """
    Safely defangs a URL so it cannot be accidentally clicked or executed
    while preserving full readability for SOC analysts.
    """
    if not url:
        return ""
    defanged = url.strip()
    defanged = re.sub(r"^https://", "hxxps://", defanged, flags=re.I)
    defanged = re.sub(r"^http://", "hxxp://", defanged, flags=re.I)
    defanged = re.sub(r"^ftp://", "fxp://", defanged, flags=re.I)
    defanged = re.sub(r"^javascript:", "j4vascript:", defanged, flags=re.I)
    defanged = re.sub(r"^vbscript:", "vbscr1pt:", defanged, flags=re.I)
    defanged = re.sub(r"^data:", "d4ta:", defanged, flags=re.I)
    defanged = defanged.replace(".", "[.]").replace("@", "[@]")
    return defanged


def is_suspicious_url(url: str) -> Tuple[bool, List[str]]:
    """Checks whether a URL matches known phishing, malware, or obfuscation patterns."""
    reasons: List[str] = []
    lower = url.lower()

    if lower.startswith(("javascript:", "vbscript:", "data:", "file:")):
        reasons.append("dangerous URI scheme")
    if SUSPICIOUS_TLD_RE.search(url):
        reasons.append("high-risk TLD")
    if SUSPICIOUS_DOMAIN_RE.search(url):
        reasons.append("credential/phishing domain pattern")
    if IP_URL_RE.search(url):
        reasons.append("raw IP address host")
    if USERINFO_OBFUSCATION_RE.search(url):
        reasons.append("userinfo (@) host obfuscation")
    if PUNYCODE_RE.search(url):
        reasons.append("IDN/punycode homograph risk")
    if SHORTENER_RE.search(url):
        reasons.append("URL shortener obfuscation")
    if EXECUTABLE_URL_RE.search(url):
        reasons.append("direct executable/archive download link")

    return len(reasons) > 0, reasons


def extract_and_analyze_urls(text: str, extra_urls: Optional[List[str]] = None) -> Dict[str, Any]:
    """Extracts URLs from email content, detects suspicious ones, and defangs all URLs."""
    found = URL_EXTRACT_RE.findall(text or "")
    if extra_urls:
        found.extend(extra_urls)

    seen = set()
    unique_urls: List[str] = []
    for u in found:
        clean_u = u.rstrip(".,;:\"')")
        if clean_u and clean_u not in seen:
            seen.add(clean_u)
            unique_urls.append(clean_u)

    suspicious_raw: List[str] = []
    suspicious_defanged: List[str] = []
    all_defanged: List[str] = []
    url_reasons: Dict[str, List[str]] = {}

    for u in unique_urls:
        d = defang_url(u)
        all_defanged.append(d)
        susp, reasons = is_suspicious_url(u)
        if susp:
            suspicious_raw.append(u)
            suspicious_defanged.append(d)
            url_reasons[d] = reasons

    return {
        "total_links": len(unique_urls),
        "suspicious_links": len(suspicious_raw),
        "flagged_urls": suspicious_defanged,
        "all_defanged_urls": all_defanged,
        "url_reasons": url_reasons,
    }


# --- Strict Allowlist HTML Sanitizer (No Scripts, No Remote Images/Resources) ---

ALLOWED_HTML_TAGS = {
    "p", "br", "div", "span", "b", "strong", "i", "em", "u", "s",
    "ul", "ol", "li", "blockquote", "pre", "code", "h1", "h2", "h3",
    "h4", "h5", "h6", "table", "thead", "tbody", "tr", "th", "td", "hr", "a",
}

VOID_HTML_TAGS = {"br", "hr"}

DROP_CONTENT_TAGS = {
    "script", "style", "iframe", "frame", "frameset", "object", "embed",
    "applet", "svg", "math", "template", "noscript", "form", "textarea",
    "select", "option", "button",
}

REMOTE_RESOURCE_TAGS = {"img", "link", "video", "audio", "source", "track"}


class _SafeEmailHTMLSanitizer(HTMLParser):
    """
    Allowlist HTML sanitizer that strips all executable tags, event handlers,
    dangerous URI schemes, and disables automatic loading of remote images/resources.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.output: List[str] = []
        self.drop_depth: int = 0
        self.blocked_scripts: int = 0
        self.blocked_remote_resources: int = 0
        self.extracted_urls: List[str] = []
        self.extracted_text: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()

        if self.drop_depth > 0:
            if t in DROP_CONTENT_TAGS:
                self.drop_depth += 1
            return

        if t in DROP_CONTENT_TAGS:
            self.drop_depth = 1
            self.blocked_scripts += 1
            return

        if t in ("meta", "base", "input"):
            self.blocked_scripts += 1
            return

        if t in REMOTE_RESOURCE_TAGS:
            self.blocked_remote_resources += 1
            attr_dict = {k.lower(): (v or "") for k, v in attrs if k}
            src = attr_dict.get("src") or attr_dict.get("href") or ""
            if src:
                self.extracted_urls.append(src)
                defanged = defang_url(src)
                self.output.append(
                    f'<span style="display:inline-block;padding:2px 6px;border:1px dashed #64748b;'
                    f'border-radius:4px;font-size:11px;color:#94a3b8;">'
                    f'[Remote {html_escape(t.upper())} Blocked: {html_escape(defanged[:120])}]</span>'
                )
            else:
                self.output.append(f'<span>[Remote {html_escape(t.upper())} Blocked]</span>')
            return

        for k, v in attrs:
            if not k:
                continue
            kl = k.lower()
            val = (v or "").strip()
            if kl.startswith("on"):
                self.blocked_scripts += 1
            if kl in ("background", "poster", "srcset") and val:
                self.blocked_remote_resources += 1
                self.extracted_urls.append(val)
            if kl == "style" and val and ("url(" in val.lower() or "expression(" in val.lower()):
                if "url(" in val.lower():
                    self.blocked_remote_resources += 1
                if "expression(" in val.lower() or "javascript:" in val.lower():
                    self.blocked_scripts += 1

        if t not in ALLOWED_HTML_TAGS:
            return

        if t == "a":
            attr_dict = {k.lower(): (v or "").strip() for k, v in attrs if k}
            href = attr_dict.get("href", "")
            if href:
                self.extracted_urls.append(href)
                lower_href = href.lower().lstrip()
                if lower_href.startswith(("javascript:", "vbscript:", "data:")):
                    self.blocked_scripts += 1
                    self.output.append(
                        '<span style="color:#f87171;text-decoration:line-through;" '
                        'title="Blocked dangerous script URI">'
                    )
                    return
                defanged = defang_url(href)
                self.output.append(
                    f'<span style="color:#38bdf8;text-decoration:underline;" '
                    f'title="Defanged link (disabled for safety): {html_escape(defanged)}">'
                )
                return
            self.output.append("<span>")
            return

        self.output.append(f"<{t}>")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self.drop_depth > 0:
            if t in DROP_CONTENT_TAGS:
                self.drop_depth -= 1
            return
        if t in REMOTE_RESOURCE_TAGS or t in ("meta", "base", "input"):
            return
        if t == "a":
            self.output.append("</span>")
            return
        if t in ALLOWED_HTML_TAGS and t not in VOID_HTML_TAGS:
            self.output.append(f"</{t}>")

    def handle_data(self, data: str) -> None:
        if self.drop_depth > 0:
            return
        self.output.append(html_escape(data))
        if data.strip():
            self.extracted_text.append(data)

    def handle_comment(self, data: str) -> None:
        if "<script" in data.lower() or "expression(" in data.lower():
            self.blocked_scripts += 1


def sanitize_html_email(raw_html: str) -> Dict[str, Any]:
    """
    Sanitizes raw HTML email content using a strict allowlist parser.
    Removes scripts, event handlers, forms, iframes, SVGs, and blocks all remote images/resources.
    """
    if not raw_html or not raw_html.strip():
        return {
            "sanitized_html": "",
            "plain_text": "",
            "blocked_scripts": 0,
            "blocked_remote_resources": 0,
            "extracted_urls": [],
        }

    parser = _SafeEmailHTMLSanitizer()
    try:
        parser.feed(raw_html[:MAX_TEXT_CHARS])
        parser.close()
    except Exception:
        escaped = html_escape(raw_html[:MAX_TEXT_CHARS])
        return {
            "sanitized_html": f"<pre>{escaped}</pre>",
            "plain_text": re.sub(r"<[^>]+>", " ", raw_html[:MAX_TEXT_CHARS]),
            "blocked_scripts": 1,
            "blocked_remote_resources": 0,
            "extracted_urls": [],
        }

    sanitized_html = "".join(parser.output).strip()
    plain_text = " ".join(" ".join(parser.extracted_text).split())

    return {
        "sanitized_html": sanitized_html,
        "plain_text": plain_text,
        "blocked_scripts": parser.blocked_scripts,
        "blocked_remote_resources": parser.blocked_remote_resources,
        "extracted_urls": parser.extracted_urls,
    }


# --- Safe Attachment & In-Memory Archive Inspection (Never Executed / Never Extracted) ---

def _inspect_zip_in_memory(payload: bytes, archive_name: str) -> List[str]:
    """
    Inspects a ZIP archive strictly in memory without extracting any file to disk.
    Detects zip bombs, zip-slip path traversal, encrypted entries, and nested executables.
    """
    warnings: List[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(payload), "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ARCHIVE_ENTRIES:
                warnings.append(
                    f"Archive '{archive_name}' contains excessive entries ({len(infos)} > {MAX_ARCHIVE_ENTRIES})."
                )
            total_uncompressed = 0
            compressed_total = max(len(payload), 1)
            for info in infos[:MAX_ARCHIVE_ENTRIES]:
                total_uncompressed += info.file_size
                member_name = info.filename or ""
                if "vbaProject.bin" in member_name or member_name.lower().endswith(".bin") and "vba" in member_name.lower():
                    warnings.append(
                        f"Embedded VBA macro binary '{_sanitize_log_value(member_name)}' detected inside '{archive_name}'."
                    )
                if ".." in member_name or member_name.startswith(("/", "\\")) or ":" in member_name:
                    warnings.append(
                        f"Zip-Slip path traversal entry detected inside '{archive_name}': '{_sanitize_log_value(member_name)}'."
                    )
                if info.flag_bits & 0x1:
                    warnings.append(
                        f"Encrypted/password-protected entry inside '{archive_name}': '{_sanitize_log_value(member_name)}' (common malware evasion technique)."
                    )
                inner_ext = os.path.splitext(member_name)[1].lower()
                if inner_ext in DANGEROUS_EXTENSIONS:
                    warnings.append(
                        f"Executable/script file '{_sanitize_log_value(member_name)}' found inside archive '{archive_name}'."
                    )
                if info.compress_size > 0 and (info.file_size / info.compress_size) > MAX_ARCHIVE_RATIO:
                    warnings.append(
                        f"High compression ratio (potential Zip Bomb) detected in '{archive_name}'."
                    )
            if total_uncompressed > MAX_ARCHIVE_UNCOMPRESSED_BYTES or (total_uncompressed / compressed_total) > MAX_ARCHIVE_RATIO:
                warnings.append(
                    f"Potential Zip Bomb detected in '{archive_name}' (uncompressed size {total_uncompressed} bytes)."
                )
    except zipfile.BadZipFile:
        warnings.append(f"Archive '{archive_name}' is corrupted or malformed ZIP data.")
    except Exception:
        warnings.append(f"Archive '{archive_name}' could not be safely inspected.")
    return warnings


def _inspect_tar_in_memory(payload: bytes, archive_name: str) -> List[str]:
    """Inspects a TAR/TGZ archive strictly in memory without extracting any files."""
    warnings: List[str] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as tf:
            members = tf.getmembers()
            if len(members) > MAX_ARCHIVE_ENTRIES:
                warnings.append(f"TAR archive '{archive_name}' exceeds maximum entry limit.")
            total_size = 0
            for m in members[:MAX_ARCHIVE_ENTRIES]:
                total_size += m.size
                if ".." in m.name or m.name.startswith(("/", "\\")) or ":" in m.name:
                    warnings.append(f"Path traversal entry inside TAR '{archive_name}': '{_sanitize_log_value(m.name)}'.")
                if m.issym() or m.islnk():
                    warnings.append(f"Symlink/hardlink entry inside TAR '{archive_name}': '{_sanitize_log_value(m.name)}'.")
                inner_ext = os.path.splitext(m.name)[1].lower()
                if inner_ext in DANGEROUS_EXTENSIONS:
                    warnings.append(f"Dangerous file '{_sanitize_log_value(m.name)}' inside TAR '{archive_name}'.")
            if total_size > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                warnings.append(f"Archive '{archive_name}' exceeds uncompressed size limit.")
    except Exception:
        warnings.append(f"TAR archive '{archive_name}' is malformed or unreadable.")
    return warnings


def _inspect_attachment_payload(
    raw_filename: str,
    content_type: str,
    payload: bytes,
) -> Dict[str, Any]:
    """Inspects an email attachment in memory without executing or saving it."""
    safe_name, had_traversal = sanitize_filename(raw_filename, fallback="unnamed_attachment")
    ext = os.path.splitext(safe_name)[1].lower()
    stem_ext = os.path.splitext(os.path.splitext(safe_name)[0])[1].lower()
    sha256_hash = hashlib.sha256(payload).hexdigest()

    warnings: List[str] = []
    is_suspicious = False
    macro_detected = False

    if had_traversal:
        is_suspicious = True
        warnings.append(f"Malicious path traversal or control characters detected in attachment filename (sanitized to '{safe_name}').")

    if ext in (".docm", ".xlsm", ".pptm", ".dotm", ".xltm", ".potm"):
        macro_detected = True

    if ext in DANGEROUS_EXTENSIONS:
        is_suspicious = True
        warnings.append(f"Dangerous executable/script/macro attachment type '{ext}' detected ('{safe_name}'). Never execute.")

    if stem_ext in DANGEROUS_EXTENSIONS:
        is_suspicious = True
        warnings.append(f"Deceptive double extension detected in attachment '{safe_name}'.")

    for sig, desc in DISALLOWED_MAGIC_SIGNATURES[:6]:
        if payload.startswith(sig):
            is_suspicious = True
            warnings.append(f"Attachment '{safe_name}' contains {desc} binary signature.")

    if payload.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        if ext in (".doc", ".xls", ".ppt", ".docm", ".xlsm", ".pptm") or b"VBA" in payload or b"Macros" in payload:
            is_suspicious = True
            macro_detected = True
            warnings.append(f"Attachment '{safe_name}' is a legacy Office compound document that may contain macros.")

    if EICAR_SIGNATURE in payload:
        is_suspicious = True
        warnings.append(f"EICAR malware test signature detected inside attachment '{safe_name}'.")

    if ext in (".zip", ".docm", ".xlsm", ".pptm", ".docx", ".xlsx") or payload.startswith(b"PK\x03\x04"):
        archive_warnings = _inspect_zip_in_memory(payload, safe_name)
        if archive_warnings:
            is_suspicious = True
            if any("vba macro" in w.lower() for w in archive_warnings):
                macro_detected = True
            warnings.extend(archive_warnings)
    elif ext in (".tar", ".tgz", ".gz"):
        archive_warnings = _inspect_tar_in_memory(payload, safe_name)
        if archive_warnings:
            is_suspicious = True
            warnings.extend(archive_warnings)

    if warnings:
        log_security_event(
            "SUSPICIOUS_ATTACHMENT",
            "WARN",
            f"Flagged attachment '{safe_name}' ({len(payload)} bytes)",
            {"sha256": sha256_hash, "warnings": len(warnings)},
        )

    return {
        "filename": safe_name,
        "original_filename_flagged": had_traversal,
        "content_type": content_type,
        "size_bytes": len(payload),
        "sha256": sha256_hash,
        "extension": ext,
        "is_suspicious": is_suspicious,
        "macro_detected": macro_detected,
        "risk_level": "High" if is_suspicious else "Low",
        "executed": False,
        "quarantined_in_memory": True,
        "warnings": warnings,
    }


# --- Optional ClamAV Antivirus Integration ---

def scan_with_clamav(content_bytes: bytes, sandbox_file_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Scans bytes/isolated file using ClamAV if available:
      1. Attempts clamd TCP INSTREAM protocol (CLAMAV_HOST / CLAMAV_PORT, default 127.0.0.1:3310).
      2. Falls back to `clamdscan` / `clamscan` CLI if installed in PATH.
    Returns a clear structured status even when ClamAV is unavailable.
    """
    host = os.environ.get("CLAMAV_HOST", "127.0.0.1")
    port = int(os.environ.get("CLAMAV_PORT", "3310"))

    try:
        with socket.create_connection((host, port), timeout=0.4) as sock:
            sock.settimeout(5.0)
            sock.sendall(b"zINSTREAM\0")
            view = memoryview(content_bytes)
            offset = 0
            chunk_sz = 32768
            while offset < len(view):
                chunk = view[offset: offset + chunk_sz]
                sock.sendall(struct.pack("!I", len(chunk)) + bytes(chunk))
                offset += len(chunk)
            sock.sendall(struct.pack("!I", 0))
            response = sock.recv(4096).decode("utf-8", errors="replace").strip("\x00 \r\n")

        if "FOUND" in response:
            sig = response.split(":", 1)[-1].replace("FOUND", "").strip()
            log_security_event("CLAMAV_THREAT_FOUND", "CRITICAL", f"ClamAV clamd detected malware: {sig}")
            return {
                "status": "infected",
                "available": True,
                "engine": "clamd",
                "signature": sig,
                "detail": f"ClamAV detected malware signature: {sig}",
            }
        if response.endswith("OK"):
            return {
                "status": "clean",
                "available": True,
                "engine": "clamd",
                "signature": None,
                "detail": "ClamAV (clamd) scan passed with no malware signatures detected.",
            }
    except (OSError, socket.timeout, ValueError):
        pass

    scanner_bin = shutil.which("clamdscan") or shutil.which("clamscan")
    if scanner_bin and sandbox_file_path and os.path.exists(sandbox_file_path):
        try:
            proc = subprocess.run(
                [scanner_bin, "--no-summary", sandbox_file_path],
                capture_output=True,
                text=True,
                timeout=8.0,
                shell=False,
            )
            out = (proc.stdout or proc.stderr or "").strip()
            if proc.returncode == 1:
                sig = out.split(":", 1)[-1].replace("FOUND", "").strip() if ":" in out else "Malware.Detected"
                log_security_event("CLAMAV_THREAT_FOUND", "CRITICAL", f"ClamAV CLI detected malware: {sig}")
                return {
                    "status": "infected",
                    "available": True,
                    "engine": os.path.basename(scanner_bin),
                    "signature": sig,
                    "detail": f"ClamAV detected malware signature: {sig}",
                }
            if proc.returncode == 0:
                return {
                    "status": "clean",
                    "available": True,
                    "engine": os.path.basename(scanner_bin),
                    "signature": None,
                    "detail": f"ClamAV ({os.path.basename(scanner_bin)}) scan passed clean.",
                }
            return {
                "status": "error",
                "available": False,
                "engine": os.path.basename(scanner_bin),
                "signature": None,
                "detail": "ClamAV CLI returned a scanner error; heuristic and signature protections applied.",
            }
        except subprocess.TimeoutExpired:
            log_security_event("CLAMAV_TIMEOUT", "WARN", "ClamAV CLI scan timed out")
            return {
                "status": "timeout",
                "available": False,
                "engine": os.path.basename(scanner_bin),
                "signature": None,
                "detail": "ClamAV scan timed out; heuristic and signature protections applied.",
            }
        except Exception:
            pass

    log_security_event(
        "CLAMAV_UNAVAILABLE",
        "INFO",
        "ClamAV unavailable; fallback heuristic, file signature, and sandbox protections applied.",
    )
    return {
        "status": "unavailable",
        "available": False,
        "engine": "none",
        "signature": None,
        "detail": (
            "ClamAV scanner unavailable (clamd service and clamscan binary not detected). "
            "Built-in file signature, HTML sanitization, attachment inspection, and sandbox protections remain active."
        ),
    }


# --- Isolated Email Parsing & Security Pipeline ---

def _walk_mime_safe(
    msg: Message,
    depth: int,
    state: Dict[str, Any],
) -> None:
    """Safely walks a MIME tree with strict depth and part count limits."""
    if depth > MAX_MIME_DEPTH:
        state["warnings"].append(
            f"MIME nesting depth exceeded limit ({MAX_MIME_DEPTH}); truncated deep parts to prevent resource exhaustion."
        )
        log_security_event("MIME_DEPTH_EXCEEDED", "WARN", "Truncated deeply nested MIME structure")
        return

    if state["parts_seen"] >= MAX_MIME_PARTS:
        if not state["parts_limit_warned"]:
            state["warnings"].append(
                f"MIME part count exceeded limit ({MAX_MIME_PARTS}); remaining parts ignored."
            )
            state["parts_limit_warned"] = True
            log_security_event("MIME_PARTS_EXCEEDED", "WARN", "Truncated excessive MIME parts")
        return

    state["parts_seen"] += 1

    if msg.is_multipart():
        for subpart in msg.iter_parts():
            _walk_mime_safe(subpart, depth + 1, state)
        return

    ctype = (msg.get_content_type() or "application/octet-stream").lower()
    disp = (msg.get_content_disposition() or "").lower()
    raw_filename = msg.get_filename()

    if disp == "attachment" or raw_filename or (not ctype.startswith("text/")):
        if len(state["attachments"]) >= MAX_ATTACHMENTS:
            if not state["att_limit_warned"]:
                state["warnings"].append(f"Attachment count exceeded limit ({MAX_ATTACHMENTS}).")
                state["att_limit_warned"] = True
            return

        try:
            payload = msg.get_payload(decode=True)
            if payload is None:
                raw_str = msg.get_payload()
                payload = raw_str.encode("utf-8", errors="replace") if isinstance(raw_str, str) else b""
        except Exception:
            payload = b""

        att_info = _inspect_attachment_payload(
            raw_filename or f"part_{state['parts_seen']}.bin",
            ctype,
            payload,
        )
        state["attachments"].append(att_info)
        state["warnings"].extend(att_info["warnings"])

        # Collect image bytes in memory for QR phishing detection (never executed/opened)
        att_ext = att_info.get("extension", "")
        if (ctype.startswith("image/") or att_ext in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}) and len(state["image_payloads"]) < 10:
            state["image_payloads"].append({
                "filename": att_info["filename"],
                "bytes": payload,
            })
        return

    try:
        content = msg.get_content()
        if not isinstance(content, str):
            content = str(content)
    except Exception:
        raw_bytes = msg.get_payload(decode=True) or b""
        content = raw_bytes.decode("utf-8", errors="replace")

    if ctype == "text/html":
        if len(state["html_parts"]) == 0:
            state["html_parts"].append(content[:MAX_TEXT_CHARS])
    else:
        if sum(len(p) for p in state["plain_parts"]) < MAX_TEXT_CHARS:
            state["plain_parts"].append(content[:MAX_TEXT_CHARS])


def _safe_header_str(val: Any, max_len: int = 1000) -> str:
    if val is None:
        return ""
    s = str(val).replace("\r", " ").replace("\n", " ").strip()
    return s[:max_len]


def _extract_headers_from_message(msg: Message, max_headers: int = 50) -> List[Dict[str, str]]:
    """Safely extracts RFC 822 headers without executing or interpreting active content."""
    extracted: List[Dict[str, str]] = []
    for idx, (k, v) in enumerate(msg.raw_items()):
        if idx >= max_headers:
            break
        val_str = _safe_header_str(msg.get(k) if k.lower() in ("from", "to", "cc", "subject", "date", "reply-to") else v)
        if not val_str:
            val_str = _safe_header_str(v)
        extracted.append({"name": _safe_header_str(k, 120), "value": val_str})
    return extracted


def _parse_email_content_internal(
    raw_bytes: bytes,
    ext: str,
    sandbox_file_path: str,
) -> Dict[str, Any]:
    """Internal worker function executed inside the isolated sandbox with timeout."""
    warnings: List[str] = []

    if EICAR_SIGNATURE in raw_bytes:
        warnings.append("EICAR antivirus test signature detected in uploaded file content.")
        log_security_event("EICAR_IN_CONTENT", "CRITICAL", "EICAR test signature found in email content")

    clamav_result = scan_with_clamav(raw_bytes, sandbox_file_path=sandbox_file_path)
    if clamav_result["status"] == "infected":
        warnings.append(f"Antivirus alert: {clamav_result['detail']}")

    sanitized_html_preview: Optional[str] = None
    blocked_scripts = 0
    blocked_remote_resources = 0
    html_extracted_urls: List[str] = []
    attachments: List[Dict[str, Any]] = []
    email_metadata: Dict[str, Any] = {
        "source_type": ext.lstrip("."),
        "subject": "",
        "sender": "",
        "recipient": "",
        "date": "",
        "reply_to": "",
        "plain_body": "",
        "has_html_body": False,
        "html_body_sanitized": None,
        "headers": [],
        "attachments": [],
    }

    if ext == ".eml":
        msg = email.message_from_bytes(raw_bytes, policy=policy.default)
        parsed_headers = _extract_headers_from_message(msg)

        subject_val = _safe_header_str(msg.get("Subject"))
        sender_val = _safe_header_str(msg.get("From"))
        to_val = _safe_header_str(msg.get("To"))
        cc_val = _safe_header_str(msg.get("Cc"))
        recipient_val = f"{to_val} (Cc: {cc_val})" if (to_val and cc_val) else (to_val or cc_val)
        date_val = _safe_header_str(msg.get("Date"))
        reply_to_val = _safe_header_str(msg.get("Reply-To"))

        headers: List[str] = []
        for key in [
            "From", "To", "Cc", "Subject", "Date", "Reply-To",
            "Return-Path", "X-Mailer", "DKIM-Signature", "Authentication-Results", "Received",
        ]:
            val = msg.get(key)
            if val:
                headers.append(f"{key}: {_safe_header_str(val)}")

        state: Dict[str, Any] = {
            "parts_seen": 0,
            "parts_limit_warned": False,
            "att_limit_warned": False,
            "plain_parts": [],
            "html_parts": [],
            "attachments": [],
            "image_payloads": [],
            "warnings": [],
        }
        _walk_mime_safe(msg, 0, state)
        warnings.extend(state["warnings"])
        attachments = state["attachments"]
        image_payloads = state["image_payloads"]
        raw_html_parts = list(state["html_parts"])

        plain_body = "\n".join(state["plain_parts"]).strip()
        html_plain_text = ""
        if state["html_parts"]:
            raw_html = "\n".join(state["html_parts"])
            html_res = sanitize_html_email(raw_html)
            sanitized_html_preview = html_res["sanitized_html"]
            html_plain_text = html_res["plain_text"]
            blocked_scripts += html_res["blocked_scripts"]
            blocked_remote_resources += html_res["blocked_remote_resources"]
            html_extracted_urls.extend(html_res["extracted_urls"])
            if not plain_body:
                plain_body = html_plain_text

        ml_body = plain_body
        if html_plain_text and html_plain_text not in plain_body:
            ml_body = f"{plain_body}\n\n{html_plain_text}".strip() if plain_body else html_plain_text

        header_str = "\n".join(headers)
        extracted_text = f"{header_str}\n\n{ml_body}".strip() if header_str else ml_body.strip()

        email_metadata.update({
            "subject": subject_val,
            "sender": sender_val,
            "recipient": recipient_val,
            "date": date_val,
            "reply_to": reply_to_val,
            "plain_body": plain_body[:MAX_TEXT_CHARS],
            "has_html_body": bool(state["html_parts"]),
            "html_body_sanitized": sanitized_html_preview,
            "headers": parsed_headers,
            "attachments": attachments,
        })
    else:
        image_payloads = []
        raw_html_parts = []
        extracted_text = raw_bytes.decode("utf-8", errors="replace")[:MAX_TEXT_CHARS]
        if re.search(r"<\s*(script|iframe|html|body|img|object|embed|svg|form|a\s+href)", extracted_text, re.I):
            raw_html_parts = [extracted_text]
            html_res = sanitize_html_email(extracted_text)
            sanitized_html_preview = html_res["sanitized_html"]
            blocked_scripts += html_res["blocked_scripts"]
            blocked_remote_resources += html_res["blocked_remote_resources"]
            html_extracted_urls.extend(html_res["extracted_urls"])

        subj_m = re.search(r"^Subject:\s*(.+)$", extracted_text, re.I | re.M)
        from_m = re.search(r"^From:\s*(.+)$", extracted_text, re.I | re.M)
        to_m = re.search(r"^To:\s*(.+)$", extracted_text, re.I | re.M)
        email_metadata.update({
            "subject": _safe_header_str(subj_m.group(1)) if subj_m else "",
            "sender": _safe_header_str(from_m.group(1)) if from_m else "",
            "recipient": _safe_header_str(to_m.group(1)) if to_m else "",
            "plain_body": extracted_text,
            "has_html_body": bool(sanitized_html_preview),
            "html_body_sanitized": sanitized_html_preview,
        })

    if blocked_scripts > 0:
        msg_warn = f"Sanitized and neutralized {blocked_scripts} executable/active HTML element(s) (scripts, event handlers, or embeds)."
        warnings.append(msg_warn)
        log_security_event("HTML_ACTIVE_CONTENT_BLOCKED", "WARN", msg_warn)

    if blocked_remote_resources > 0:
        msg_res = f"Blocked {blocked_remote_resources} remote image/external resource(s) to prevent tracking pixels and external fetches."
        warnings.append(msg_res)
        log_security_event("REMOTE_RESOURCES_BLOCKED", "INFO", msg_res)

    # Attach ClamAV status onto attachment records for transparent reporting
    for att in attachments:
        att["clamav_status"] = clamav_result.get("status", "unavailable")

    return {
        "extracted_text": extracted_text,
        "email_metadata": email_metadata,
        "sanitized_html_preview": sanitized_html_preview,
        "blocked_scripts": blocked_scripts,
        "blocked_remote_resources": blocked_remote_resources,
        "html_extracted_urls": html_extracted_urls,
        "attachments": attachments,
        "image_payloads": image_payloads,
        "raw_html_parts": raw_html_parts,
        "clamav_scan": clamav_result,
        "warnings": list(dict.fromkeys(warnings)),
    }


def process_uploaded_email_in_sandbox(
    raw_bytes: bytes,
    ext: str,
    safe_filename: str,
    timeout_seconds: float = PROCESSING_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Processes an uploaded email inside an isolated temporary directory with a strict timeout.
    Guarantees cleanup of temporary files and prevents execution of any email content.
    """
    with tempfile.TemporaryDirectory(prefix="mailshield_iso_") as tmpdir:
        sandbox_path = os.path.join(tmpdir, f"{uuid.uuid4().hex}{ext}")
        with open(sandbox_path, "wb") as f:
            f.write(raw_bytes)
        try:
            os.chmod(sandbox_path, 0o600)
        except Exception:
            pass

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_parse_email_content_internal, raw_bytes, ext, sandbox_path)
            try:
                return future.result(timeout=timeout_seconds)
            except concurrent.futures.TimeoutError:
                log_security_event(
                    "SANDBOX_TIMEOUT",
                    "ERROR",
                    f"Processing timed out after {timeout_seconds}s",
                    {"filename": safe_filename},
                )
                raise SandboxTimeoutError(
                    f"Email processing timed out after {timeout_seconds:.0f}s due to resource limits."
                )


def inspect_inline_email_security(combined_text: str) -> Dict[str, Any]:
    """
    Applies HTML sanitization, remote resource blocking, and URL defanging
    to raw pasted or structured email text (POST /predict, POST /analyze).
    """
    warnings: List[str] = []
    sanitized_html_preview: Optional[str] = None
    blocked_scripts = 0
    blocked_remote_resources = 0
    html_extracted_urls: List[str] = []

    if re.search(r"<\s*(script|iframe|html|body|img|object|embed|svg|form|a\s+href)", combined_text, re.I):
        html_res = sanitize_html_email(combined_text)
        sanitized_html_preview = html_res["sanitized_html"]
        blocked_scripts = html_res["blocked_scripts"]
        blocked_remote_resources = html_res["blocked_remote_resources"]
        html_extracted_urls = html_res["extracted_urls"]

        if blocked_scripts > 0:
            warnings.append(
                f"Sanitized and neutralized {blocked_scripts} executable/active HTML element(s)."
            )
            log_security_event("INLINE_HTML_SANITIZED", "WARN", f"Blocked {blocked_scripts} active HTML elements")
        if blocked_remote_resources > 0:
            warnings.append(
                f"Blocked {blocked_remote_resources} remote image/external resource(s)."
            )

    if EICAR_SIGNATURE.decode("ascii") in combined_text:
        warnings.append("EICAR antivirus test signature detected in message content.")
        log_security_event("EICAR_IN_INLINE_TEXT", "CRITICAL", "EICAR signature found in inline email text")

    return {
        "sanitized_html_preview": sanitized_html_preview,
        "blocked_scripts": blocked_scripts,
        "blocked_remote_resources": blocked_remote_resources,
        "html_extracted_urls": html_extracted_urls,
        "warnings": warnings,
    }
