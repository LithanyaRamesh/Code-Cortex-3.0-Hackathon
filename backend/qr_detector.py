"""
MailShield AI — QR Code Phishing ("Quishing") Detection Module.

Safely scans image attachments and inline base64-encoded images in emails for QR codes
using OpenCV (`cv2.QRCodeDetector`), decodes embedded URLs/payloads strictly in memory,
and analyzes them through the URL & Domain Impersonation detection engines.

Security invariants:
- Never executes image files or opens decoded URLs.
- Never fetches remote images (only inspects attached or inline base64 image bytes).
- Enforces strict image pixel & byte size limits to prevent decompression bombs.
"""
import base64
import io
import re
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from domain_impersonation import check_domain_impersonation
from security import defang_url, is_suspicious_url, log_security_event


MAX_QR_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB per image
MAX_QR_IMAGES_PER_EMAIL = 10
MAX_IMAGE_PIXELS = 20_000_000  # Prevent decompression bombs

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
DATA_IMAGE_RE = re.compile(
    r"data:image/(?:png|jpeg|jpg|gif|bmp|webp);base64,([A-Za-z0-9+/=\s]+)",
    re.I,
)
URL_IN_QR_RE = re.compile(r"(?:https?|ftp|javascript|vbscript|data)://[^\s]+", re.I)


def decode_qr_from_image_bytes(image_bytes: bytes) -> List[str]:
    """
    Decodes all QR codes found in raw image bytes strictly in memory.
    Uses PIL pixel-limit verification followed by OpenCV QRCodeDetector.
    """
    if not image_bytes or len(image_bytes) > MAX_QR_IMAGE_BYTES:
        return []

    # Verify image safely with Pillow pixel bomb limit
    try:
        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            pil_img.verify()
    except Exception:
        return []

    # Decode to BGR array for OpenCV
    try:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            # Handle GIF/RGBA fallback via Pillow -> RGB -> numpy
            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                rgb = pil_img.convert("RGB")
                img = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        return []

    if img is None:
        return []

    detector = cv2.QRCodeDetector()
    decoded_values: List[str] = []

    try:
        ok, decoded_info, _, _ = detector.detectAndDecodeMulti(img)
        if ok and decoded_info:
            for val in decoded_info:
                if val and val.strip():
                    decoded_values.append(val.strip())
    except Exception:
        pass

    if not decoded_values:
        try:
            val, _, _ = detector.detectAndDecode(img)
            if val and val.strip():
                decoded_values.append(val.strip())
        except Exception:
            pass

    return list(dict.fromkeys(decoded_values))


def _analyze_decoded_qr_payload(payload: str, source_name: str) -> Dict[str, Any]:
    """Analyzes a decoded QR string/URL without ever visiting or executing it."""
    urls = URL_IN_QR_RE.findall(payload)
    is_url = len(urls) > 0 or payload.lower().startswith(("http://", "https://", "www."))
    target_url = urls[0] if urls else (payload if is_url else "")

    reasons: List[str] = []
    suspicious = False
    impersonation_finding = None

    if target_url:
        url_susp, url_reasons = is_suspicious_url(target_url)
        if url_susp:
            suspicious = True
            reasons.extend(url_reasons)

        # Extract host for domain impersonation check
        host_match = re.match(r"^(?:https?://)?([^/:?#]+)", target_url, re.I)
        if host_match:
            impersonation_finding = check_domain_impersonation(
                host_match.group(1),
                source=f"qr_code:{source_name}",
            )
            if impersonation_finding:
                suspicious = True
                reasons.append(impersonation_finding["reason"])
    elif any(k in payload.lower() for k in ("otpauth://", "javascript:", "vbscript:", "bitcoin:", "wire")):
        suspicious = True
        reasons.append("non-standard or potentially risky QR action URI")

    defanged_payload = defang_url(payload) if is_url else re.sub(
        r"https?://[^\s]+", lambda m: defang_url(m.group(0)), payload, flags=re.I
    )

    return {
        "source": source_name,
        "payload_defanged": defanged_payload[:300],
        "is_url": is_url,
        "is_suspicious": suspicious,
        "reasons": list(dict.fromkeys(reasons)),
        "domain_impersonation": impersonation_finding,
        "raw_url_for_engine": target_url if target_url else None,
    }


def scan_images_for_qr_phishing(
    image_items: List[Dict[str, Any]],
    html_contents: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Scans attached images and inline base64 HTML images for QR codes and analyzes decoded URLs.
    Args:
        image_items: List of {"filename": str, "bytes": bytes}
        html_contents: Optional list of raw HTML parts (for inline data:image/... base64 QR scanning)
    """
    candidates: List[Dict[str, Any]] = list(image_items[:MAX_QR_IMAGES_PER_EMAIL])

    if html_contents and len(candidates) < MAX_QR_IMAGES_PER_EMAIL:
        for html_str in html_contents:
            for idx, m in enumerate(DATA_IMAGE_RE.finditer(html_str or "")):
                if len(candidates) >= MAX_QR_IMAGES_PER_EMAIL:
                    break
                b64_data = re.sub(r"\s+", "", m.group(1))
                try:
                    raw_img = base64.b64decode(b64_data, validate=True)
                    candidates.append({
                        "filename": f"inline_embedded_image_{idx + 1}.png",
                        "bytes": raw_img,
                    })
                except Exception:
                    continue

    decoded_items: List[Dict[str, Any]] = []
    warnings: List[str] = []
    extracted_urls: List[str] = []
    suspicious_count = 0

    for item in candidates:
        fname = item.get("filename", "image.png")
        raw_bytes = item.get("bytes", b"")
        qr_texts = decode_qr_from_image_bytes(raw_bytes)
        for txt in qr_texts:
            analyzed = _analyze_decoded_qr_payload(txt, fname)
            if analyzed.get("raw_url_for_engine"):
                extracted_urls.append(analyzed["raw_url_for_engine"])
            # Strip raw_url_for_engine before returning to API/UI
            analyzed_public = {k: v for k, v in analyzed.items() if k != "raw_url_for_engine"}
            decoded_items.append(analyzed_public)

            if analyzed["is_suspicious"]:
                suspicious_count += 1
                warn_msg = (
                    f"QR Code Phishing Alert: Image '{fname}' contains QR code pointing to "
                    f"suspicious target {analyzed['payload_defanged']} ({'; '.join(analyzed['reasons'])})."
                )
                warnings.append(warn_msg)
                log_security_event("QR_PHISHING_DETECTED", "WARN", warn_msg)
            else:
                info_msg = (
                    f"QR Code detected in '{fname}' pointing to {analyzed['payload_defanged']} "
                    "(never visited automatically)."
                )
                warnings.append(info_msg)
                log_security_event("QR_CODE_DECODED", "INFO", info_msg)

    return {
        "images_scanned": len(candidates),
        "qr_codes_found": len(decoded_items),
        "suspicious_qr_count": suspicious_count,
        "decoded_items": decoded_items,
        "extracted_urls": extracted_urls,
        "warnings": list(dict.fromkeys(warnings)),
    }
