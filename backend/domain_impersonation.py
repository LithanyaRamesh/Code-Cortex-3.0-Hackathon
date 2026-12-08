"""
MailShield AI — Domain Impersonation & Lookalike Domain Detection Module.

Detects:
1. Character substitution / homoglyphs (e.g., paypa1.com, micros0ft.com, rnicrosoft.com).
2. Typosquatting via Levenshtein edit distance against configurable trusted domains.
3. Misleading subdomains / brand-in-subdomain tricks (e.g., paypal.com.verify-login.xyz).
4. Suspicious Punycode / IDN homograph domains (xn--...).
5. Sender display-name spoofing vs. actual sender / Reply-To domain mismatch.
"""
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from security import defang_url


# Configurable trusted brand domains (can be overridden via TRUSTED_DOMAINS env var)
DEFAULT_TRUSTED_DOMAINS: List[str] = [
    "google.com",
    "gmail.com",
    "microsoft.com",
    "office.com",
    "outlook.com",
    "github.com",
    "paypal.com",
    "amazon.com",
    "apple.com",
    "icloud.com",
    "netflix.com",
    "linkedin.com",
    "stripe.com",
    "chase.com",
    "bankofamerica.com",
    "wellsfargo.com",
    "dropbox.com",
    "slack.com",
    "zoom.us",
    "dhl.com",
    "fedex.com",
    "ups.com",
]


def get_trusted_domains() -> List[str]:
    """Loads trusted domains from TRUSTED_DOMAINS env var merged with defaults."""
    env_val = os.environ.get("TRUSTED_DOMAINS", "").strip()
    if not env_val:
        return list(DEFAULT_TRUSTED_DOMAINS)
    custom = [d.strip().lower() for d in env_val.split(",") if d.strip()]
    merged = list(dict.fromkeys(custom + DEFAULT_TRUSTED_DOMAINS))
    return merged


# Common homoglyph & visual character-substitution mappings
HOMOGLYPH_MAP = str.maketrans({
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "8": "b",
    "@": "a",
    "$": "s",
})


def _normalize_homoglyphs(label: str) -> str:
    """Normalizes common visual character substitutions to canonical ASCII letters."""
    s = label.lower().translate(HOMOGLYPH_MAP)
    s = s.replace("rn", "m").replace("vv", "w").replace("cl", "d")
    return s


def _levenshtein(a: str, b: str) -> int:
    """Computes Levenshtein edit distance between two short strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _extract_registrable_domain(host: str) -> str:
    """Extracts approximate registrable domain (last two labels, or 3 for co.uk-style)."""
    host = host.lower().strip(".")
    if ":" in host:
        host = host.split(":", 1)[0]
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return host
    if len(parts[-1]) == 2 and parts[-2] in ("co", "com", "org", "net", "gov", "ac"):
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _extract_email_address_and_display(header_val: str) -> Tuple[str, str]:
    """Parses 'Display Name <user@domain.com>' into (display_name, domain)."""
    if not header_val:
        return "", ""
    m = re.search(r"^(.*?)\s*<([^<>@\s]+@([^<>@\s]+))>", header_val.strip())
    if m:
        display = m.group(1).strip().strip("\"'")
        domain = m.group(3).strip().lower()
        return display, domain
    m2 = re.search(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})", header_val)
    if m2:
        return "", m2.group(2).strip().lower()
    return header_val.strip(), ""


def check_domain_impersonation(
    host: str,
    source: str = "url",
    trusted_domains: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Evaluates a single domain/hostname against trusted domains for impersonation signals.
    Returns a finding dict if suspicious, or None if clean/trusted.
    """
    if not host:
        return None

    clean_host = host.lower().strip().strip(".")
    if ":" in clean_host:
        clean_host = clean_host.split(":", 1)[0]
    if "@" in clean_host:
        clean_host = clean_host.split("@")[-1]

    # Skip pure IPv4 addresses (handled by URL IP check)
    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", clean_host):
        return None

    trusted = [d.lower() for d in (trusted_domains or get_trusted_domains())]
    reg_domain = _extract_registrable_domain(clean_host)

    # Exact trusted domain or legitimate subdomain of a trusted domain -> Safe
    if reg_domain in trusted or clean_host in trusted:
        return None

    techniques: List[str] = []
    reasons: List[str] = []
    matched_brand: Optional[str] = None

    # 1. Suspicious Punycode / IDN Homograph Check
    if "xn--" in clean_host:
        techniques.append("punycode_idn")
        decoded_idn = clean_host
        try:
            decoded_idn = clean_host.encode("ascii").decode("idna")
        except Exception:
            pass
        reasons.append(
            f"Uses Punycode/IDN encoding ('{clean_host}' -> '{decoded_idn}'), commonly used for Unicode homograph spoofing."
        )

    # Extract host label without TLD for brand comparison
    reg_label = reg_domain.split(".")[0] if "." in reg_domain else reg_domain
    norm_reg_label = _normalize_homoglyphs(reg_label)

    for td in trusted:
        brand = td.split(".")[0]
        if len(brand) < 3:
            continue

        # 2. Misleading subdomain / brand-in-subdomain or hyphenated brand lure
        if clean_host != reg_domain and (brand in clean_host.replace(reg_domain, "")):
            techniques.append("misleading_subdomain")
            matched_brand = td
            reasons.append(
                f"Embeds trusted brand '{brand}' inside a subdomain or prefix of unrelated domain '{reg_domain}'."
            )
            break

        if brand in reg_label and reg_domain != td:
            techniques.append("brand_combo_domain")
            matched_brand = td
            reasons.append(
                f"Combines trusted brand name '{brand}' with extra keywords in '{reg_domain}' instead of official '{td}'."
            )
            break

        # 3. Character substitution / homoglyph match (e.g., paypa1 vs paypal, micros0ft vs microsoft)
        if reg_label != brand and norm_reg_label == brand:
            techniques.append("character_substitution")
            matched_brand = td
            reasons.append(
                f"Uses character substitution/homoglyph ('{reg_label}' mimics '{brand}') to impersonate '{td}'."
            )
            break

        # Also check digit-to-i substitution ('1' -> 'i', e.g., m1crosoft)
        alt_norm = reg_label.replace("1", "i").translate(HOMOGLYPH_MAP).replace("rn", "m").replace("vv", "w")
        if reg_label != brand and alt_norm == brand:
            techniques.append("character_substitution")
            matched_brand = td
            reasons.append(
                f"Uses lookalike character substitution ('{reg_label}' mimics '{brand}') to impersonate '{td}'."
            )
            break

        # 4. Typosquatting via edit distance (1-2 chars on brand >= 5 chars, or 1 char on shorter)
        max_dist = 2 if len(brand) >= 6 else 1
        dist = _levenshtein(reg_label, brand)
        if 0 < dist <= max_dist:
            techniques.append("typosquatting")
            matched_brand = td
            reasons.append(
                f"Lookalike domain '{reg_domain}' is within {dist} character edit(s) of trusted domain '{td}'."
            )
            break

    if not techniques:
        return None

    return {
        "domain": defang_url(clean_host),
        "registrable_domain": defang_url(reg_domain),
        "source": source,
        "target_brand": matched_brand,
        "techniques": list(dict.fromkeys(techniques)),
        "reason": " ".join(reasons),
        "risk_level": "High",
    }


def analyze_domain_impersonation(
    combined_text: str,
    sender_header: str = "",
    reply_to_header: str = "",
    extra_urls: Optional[List[str]] = None,
    trusted_domains: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Performs comprehensive domain impersonation detection across:
    - Sender (From) and Reply-To headers
    - Sender display name vs. actual sender domain
    - All URLs extracted from text, HTML, and QR codes
    """
    trusted = [d.lower() for d in (trusted_domains or get_trusted_domains())]
    findings: List[Dict[str, Any]] = []
    seen_keys = set()

    # Extract From / Reply-To from combined text if not passed explicitly
    if not sender_header:
        m = re.search(r"^From:\s*(.+)$", combined_text, re.I | re.M)
        if m:
            sender_header = m.group(1).strip()
    if not reply_to_header:
        m = re.search(r"^Reply-To:\s*(.+)$", combined_text, re.I | re.M)
        if m:
            reply_to_header = m.group(1).strip()

    display_name, sender_domain = _extract_email_address_and_display(sender_header)
    _, reply_to_domain = _extract_email_address_and_display(reply_to_header)

    sender_reg = _extract_registrable_domain(sender_domain) if sender_domain else ""
    sender_status = "unknown"

    if sender_domain:
        if sender_reg in trusted:
            sender_status = "trusted_domain"
        else:
            sender_status = "external_unverified"
            f = check_domain_impersonation(sender_domain, source="sender_from", trusted_domains=trusted)
            if f:
                sender_status = "impersonation_suspected"
                key = (f["domain"], f["source"])
                seen_keys.add(key)
                findings.append(f)

        # Display-name spoofing check (e.g., "PayPal Support <attacker@random.xyz>")
        if display_name and sender_reg not in trusted:
            disp_lower = display_name.lower()
            for td in trusted:
                brand = td.split(".")[0]
                if len(brand) >= 4 and re.search(rf"\b{re.escape(brand)}\b", disp_lower):
                    sender_status = "display_name_spoof"
                    findings.append({
                        "domain": defang_url(sender_domain),
                        "registrable_domain": defang_url(sender_reg),
                        "source": "display_name_mismatch",
                        "target_brand": td,
                        "techniques": ["display_name_spoofing"],
                        "reason": (
                            f"Display name '{display_name}' references trusted brand '{brand}', "
                            f"but actual sender domain is unrelated '{defang_url(sender_reg)}'."
                        ),
                        "risk_level": "High",
                    })
                    break

    if reply_to_domain:
        reply_reg = _extract_registrable_domain(reply_to_domain)
        f = check_domain_impersonation(reply_to_domain, source="reply_to", trusted_domains=trusted)
        if f and (f["domain"], f["source"]) not in seen_keys:
            seen_keys.add((f["domain"], f["source"]))
            findings.append(f)
        if sender_reg and reply_reg and sender_reg != reply_reg:
            findings.append({
                "domain": defang_url(reply_to_domain),
                "registrable_domain": defang_url(reply_reg),
                "source": "reply_to_mismatch",
                "target_brand": defang_url(sender_reg),
                "techniques": ["reply_to_mismatch"],
                "reason": (
                    f"Reply-To domain '{defang_url(reply_reg)}' differs from From domain '{defang_url(sender_reg)}', "
                    "which is a common BEC/phishing diversion tactic."
                ),
                "risk_level": "Medium",
            })

    # Inspect all URL hosts in email + QR codes
    urls = re.findall(r"https?://[^\s\"'<>()]+", combined_text or "", re.I)
    if extra_urls:
        urls.extend(extra_urls)

    for u in urls:
        try:
            parsed = urlparse(u)
            host = parsed.hostname or ""
        except Exception:
            host = ""
        if not host:
            continue
        f = check_domain_impersonation(host, source="embedded_url", trusted_domains=trusted)
        if f and (f["domain"], f["source"]) not in seen_keys:
            seen_keys.add((f["domain"], f["source"]))
            findings.append(f)

    return {
        "impersonation_detected": len(findings) > 0,
        "findings": findings,
        "sender_domain": defang_url(sender_domain) if sender_domain else "",
        "sender_authenticity_status": sender_status,
        "trusted_domains_count": len(trusted),
    }
