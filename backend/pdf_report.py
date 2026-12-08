"""
MailShield AI — Downloadable PDF Security Report Generator.

Generates clean, sanitized PDF threat reports using ReportLab containing:
- Scan classification, Risk Score (0-100), and ML confidence
- Email summary (Subject, Sender, Recipient — omitting sensitive raw body/attachments)
- Authentication alignment (SPF, DKIM, DMARC)
- Domain impersonation, QR code analysis, URL analysis (defanged), and attachment scan status
- Specific classification reasons and actionable SOC recommendations
"""
import io
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape as xml_escape


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(xml_escape(str(text or "—")), style)


def generate_scan_pdf_report(scan: Dict[str, Any]) -> bytes:
    """
    Renders a structured PDF security report for a stored scan record.
    Avoids including sensitive raw email bodies or full credentials.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"MailShield AI Security Report - {scan.get('scan_id', '')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MS_Title",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "MS_Sub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "MS_H2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0369a1"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "MS_Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    cell_style = ParagraphStyle(
        "MS_Cell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1e293b"),
    )

    elements: List[Any] = []

    scan_id = scan.get("scan_id", "SCAN-UNKNOWN")
    verdict = scan.get("verdict", "UNKNOWN")
    risk_level = scan.get("risk_level", "Unknown")
    risk_score = scan.get("risk_score")
    if risk_score is None:
        prob = float(scan.get("model_probability_spam", 0.0))
        risk_score = int(round(prob * 100))

    confidence = scan.get("confidence", 0.0)
    prob_spam = float(scan.get("model_probability_spam", 0.0)) * 100.0
    timestamp = scan.get("timestamp") or scan.get("created_at") or ""

    # Header
    elements.append(_p("MailShield AI — Email Security Threat Report", title_style))
    elements.append(_p(f"Scan ID: {scan_id}  |  Generated: {timestamp} UTC  |  Sanitized Executive Summary", subtitle_style))

    # 1. Classification Summary Table
    elements.append(_p("1. Threat Classification & ML Summary", h2_style))
    summary_data = [
        [_p("Overall Verdict", cell_style), _p(verdict, cell_style), _p("Risk Level / Score", cell_style), _p(f"{risk_level} ({risk_score}/100)", cell_style)],
        [_p("ML Prediction", cell_style), _p("Spam / Phishing" if prob_spam >= 50 else "Legitimate", cell_style), _p("ML Confidence", cell_style), _p(f"{confidence}% (Spam Prob: {prob_spam:.1f}%)", cell_style)],
        [_p("SPF / DKIM / DMARC", cell_style), _p(f"SPF: {scan.get('spf', 'UNKNOWN')} | DKIM: {scan.get('dkim', 'NONE')} | DMARC: {scan.get('dmarc', 'UNKNOWN')}", cell_style), _p("Suspicious Links", cell_style), _p(str(scan.get("suspicious_links", 0)), cell_style)],
    ]
    t_summary = Table(summary_data, colWidths=[1.4 * inch, 2.2 * inch, 1.4 * inch, 2.1 * inch])
    t_summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t_summary)

    # 2. Email Summary (Non-sensitive metadata only)
    elements.append(_p("2. Email Metadata Summary (Sanitized)", h2_style))
    em = scan.get("extracted_email") or {}
    subject_line = em.get("subject") or scan.get("subject_preview") or "(No Subject)"
    sender_line = em.get("sender") or "(Not Provided)"
    recipient_line = em.get("recipient") or "(Not Provided)"

    meta_data = [
        [_p("Subject", cell_style), _p(subject_line[:180], cell_style)],
        [_p("Sender", cell_style), _p(sender_line[:160], cell_style)],
        [_p("Recipient", cell_style), _p(recipient_line[:160], cell_style)],
        [_p("Privacy Notice", cell_style), _p("Full raw body and attachment contents are intentionally omitted from this PDF report.", cell_style)],
    ]
    t_meta = Table(meta_data, colWidths=[1.4 * inch, 5.7 * inch])
    t_meta.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t_meta)

    # 3. Specific Reasons & Threat Indicators
    elements.append(_p("3. Classification Reasons & Threat Indicators", h2_style))
    elements.append(_p(scan.get("explanation", "No explanation available."), body_style))
    elements.append(Spacer(1, 6))

    indicators = scan.get("indicators") or []
    if indicators:
        ind_rows = [[_p("Severity", cell_style), _p("Indicator", cell_style), _p("Detail", cell_style)]]
        for ind in indicators[:12]:
            ind_rows.append([
                _p(ind.get("level", "INFO"), cell_style),
                _p(ind.get("title", ""), cell_style),
                _p(ind.get("detail", ""), cell_style),
            ])
        t_ind = Table(ind_rows, colWidths=[0.85 * inch, 2.25 * inch, 4.0 * inch])
        t_ind.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(t_ind)

    # 4. Domain Impersonation, URLs, QR & Attachment Analysis
    elements.append(_p("4. Domain, URL, QR Code & Attachment Findings", h2_style))
    domain_imp = scan.get("domain_impersonation") or {}
    qr_analysis = scan.get("qr_analysis") or {}
    attachments = scan.get("attachments") or []
    defanged_urls = scan.get("defanged_urls") or []
    clamav = scan.get("clamav_scan") or {}

    findings_lines: List[str] = []
    if domain_imp.get("impersonation_detected"):
        for f in domain_imp.get("findings", [])[:5]:
            findings_lines.append(f"• Domain Impersonation ({f.get('domain')}): {f.get('reason')}")
    else:
        findings_lines.append("• Domain Impersonation: No lookalike/homoglyph domain spoofing detected.")

    if qr_analysis.get("qr_codes_found", 0) > 0:
        findings_lines.append(
            f"• QR Code Analysis: {qr_analysis.get('qr_codes_found')} QR code(s) decoded "
            f"({qr_analysis.get('suspicious_qr_count', 0)} suspicious)."
        )
        for q in qr_analysis.get("decoded_items", [])[:4]:
            findings_lines.append(f"   - [{q.get('source')}] {q.get('payload_defanged')}")
    else:
        findings_lines.append("• QR Code Analysis: No QR codes detected in inspected images.")

    if defanged_urls:
        findings_lines.append(f"• Defanged URLs ({len(defanged_urls)}): " + ", ".join(defanged_urls[:5]))
    else:
        findings_lines.append("• Defanged URLs: None detected.")

    if attachments:
        for att in attachments[:6]:
            findings_lines.append(
                f"• Attachment '{att.get('filename')}' ({att.get('size_bytes')} bytes, "
                f"Risk: {att.get('risk_level')}, Executed: False): "
                + ("; ".join(att.get("warnings", [])) or "No dangerous signatures detected")
            )
    else:
        findings_lines.append("• Attachments: None present.")

    if clamav:
        findings_lines.append(f"• ClamAV Scanner: {str(clamav.get('status', 'unavailable')).upper()} — {clamav.get('detail', '')}")

    for line in findings_lines:
        elements.append(_p(line, body_style))

    # 5. Security Recommendations
    elements.append(_p("5. Recommended Security Actions", h2_style))
    if risk_level in ("Critical", "Elevated"):
        recs = [
            "1. Quarantine this message immediately and prevent end-user interaction.",
            "2. Do not click embedded links, scan QR codes, or open/execute attachments.",
            "3. Block the offending sender domain/IP and notify SOC / affected recipients.",
            "4. Verify any financial or credential requests out-of-band via trusted channels.",
        ]
    else:
        recs = [
            "1. Message passed ML and heuristic threat filters with low risk.",
            "2. Continue standard verification before acting on unexpected payment or login prompts.",
        ]
    for r in recs:
        elements.append(_p(r, body_style))

    doc.build(elements)
    return buf.getvalue()
