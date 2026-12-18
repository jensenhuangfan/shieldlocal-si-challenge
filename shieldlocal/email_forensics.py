"""Offline RFC-5322 / .eml email header and authentication forensics.

Parses raw email headers or pasted message headers strictly in memory without
executing HTML, fetching remote images, or loading attachments.
"""

from __future__ import annotations

import email
import email.policy
import math
import re
from dataclasses import asdict, dataclass
from email.utils import parseaddr

from shieldlocal.url_forensics import PROTECTED_DOMAINS, extract_urls

_BRAND_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("apple", "apple.com"),
    ("icloud", "icloud.com"),
    ("paypal", "paypal.com"),
    ("venmo", "venmo.com"),
    ("chase", "chase.com"),
    ("bank of america", "bankofamerica.com"),
    ("wells fargo", "wellsfargo.com"),
    ("microsoft", "microsoft.com"),
    ("google", "google.com"),
    ("discord", "discord.com"),
    ("federal student aid", "studentaid.gov"),
    ("fafsa", "studentaid.gov"),
    ("irs", "irs.gov"),
    ("usps", "usps.com"),
    ("amazon", "amazon.com"),
)


@dataclass(frozen=True)
class EmailHeaderFlag:
    code: str
    severity: str
    label: str
    detail: str
    weight: float


def _domain_of(addr: str) -> str:
    _, email_addr = parseaddr(addr or "")
    if "@" not in email_addr:
        return ""
    return email_addr.rsplit("@", 1)[1].strip().lower()


def _mask_address(addr: str) -> str:
    display, email_addr = parseaddr(addr or "")
    if "@" not in email_addr:
        return addr.strip()[:120]
    local, domain = email_addr.rsplit("@", 1)
    masked_local = f"{local[:1]}***" if local else "***"
    masked = f"{masked_local}@{domain.lower()}"
    return f"{display} <{masked}>" if display else masked


def looks_like_raw_email(raw: str) -> bool:
    """Heuristic check for raw RFC-5322 / pasted email headers."""
    if not raw:
        return False
    header_hits = sum(
        1
        for pat in (
            r"^from:\s",
            r"^reply-to:\s",
            r"^return-path:\s",
            r"^subject:\s",
            r"^authentication-results:\s",
            r"^received-spf:\s",
        )
        if re.search(pat, raw, re.IGNORECASE | re.MULTILINE)
    )
    return header_hits >= 2


def parse_and_inspect_email(raw_email: str) -> dict[str, object]:
    """Parse raw .eml / headers safely and detect spoofing or SPF/DKIM/DMARC failures."""
    if not raw_email or not raw_email.strip():
        return {
            "detected_headers": False,
            "flags": [],
            "header_score": 0.0,
            "headers": {},
            "subject": "",
            "body_text": "",
            "extracted_urls": [],
        }

    msg = email.parser.Parser(policy=email.policy.default).parsestr(raw_email)
    from_raw = str(msg.get("From") or "")
    reply_to_raw = str(msg.get("Reply-To") or "")
    return_path_raw = str(msg.get("Return-Path") or "")
    subject = str(msg.get("Subject") or "")
    auth_results = " ".join(str(v) for v in (msg.get_all("Authentication-Results") or []))
    received_spf = " ".join(str(v) for v in (msg.get_all("Received-SPF") or []))

    from_display, from_email = parseaddr(from_raw)
    from_dom = _domain_of(from_raw)
    reply_dom = _domain_of(reply_to_raw)
    ret_dom = _domain_of(return_path_raw)

    flags: list[EmailHeaderFlag] = []

    if from_dom and reply_dom and from_dom != reply_dom and not reply_dom.endswith("." + from_dom):
        flags.append(
            EmailHeaderFlag(
                code="REPLY_TO_MISMATCH",
                severity="high",
                label="Reply-To Domain Mismatch",
                detail=f"Visible sender domain '{from_dom}' routes replies to different domain '{reply_dom}'.",
                weight=0.45,
            )
        )

    if from_dom and ret_dom and from_dom != ret_dom and not ret_dom.endswith("." + from_dom):
        flags.append(
            EmailHeaderFlag(
                code="RETURN_PATH_MISMATCH",
                severity="medium",
                label="Return-Path Bounce Domain Mismatch",
                detail=f"Visible From '{from_dom}' differs from Return-Path '{ret_dom}'.",
                weight=0.25,
            )
        )

    display_lower = (from_display or "").lower()
    if display_lower and from_dom:
        for brand_kw, official_dom in _BRAND_KEYWORDS:
            if brand_kw in display_lower and from_dom != official_dom and not from_dom.endswith("." + official_dom):
                flags.append(
                    EmailHeaderFlag(
                        code="DISPLAY_BRAND_MISMATCH",
                        severity="critical",
                        label=f"Display Name Impersonates {brand_kw.title()}",
                        detail=f"Display name mentions '{brand_kw}' while actual sender domain is '{from_dom}' (not '{official_dom}').",
                        weight=0.58,
                    )
                )
                break

    combined_auth = f"{auth_results} {received_spf}".lower()
    failed_checks = [
        proto.upper()
        for proto in ("spf", "dkim", "dmarc")
        if re.search(rf"\b{proto}=(?:fail|softfail|temperror|permerror)\b", combined_auth)
        or (proto == "spf" and re.search(r"\b(?:fail|softfail)\b", received_spf.lower()))
    ]
    if failed_checks:
        flags.append(
            EmailHeaderFlag(
                code="AUTH_HEADER_FAILURE",
                severity="critical",
                label=f"Email Authentication Failed ({', '.join(failed_checks)})",
                detail=f"Header records failed sender verification: {', '.join(failed_checks)}.",
                weight=0.55,
            )
        )

    # Extract text/plain safely without executing HTML
    body_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disp:
                continue
            if ctype == "text/plain":
                try:
                    body_parts.append(str(part.get_content()))
                except Exception:
                    pass
    else:
        if msg.get_content_type() in ("text/plain", "text/html", ""):
            try:
                raw_payload = str(msg.get_content())
            except Exception:
                raw_payload = ""
            if msg.get_content_type() == "text/html":
                raw_payload = re.sub(r"<[^>]+>", " ", raw_payload)
            body_parts.append(raw_payload)

    body_text = "\n".join(p.strip() for p in body_parts if p and p.strip())
    extracted_urls = extract_urls(f"{subject}\n{body_text}")

    raw_sum = sum(f.weight for f in flags)
    header_score = min(0.99, 1.0 - math.exp(-1.25 * raw_sum)) if raw_sum > 0 else 0.0

    return {
        "detected_headers": bool(from_raw or reply_to_raw or return_path_raw or auth_results or received_spf),
        "flags": [asdict(f) for f in flags],
        "header_score": round(header_score, 4),
        "headers": {
            "from": _mask_address(from_raw) if from_raw else "",
            "from_domain": from_dom,
            "reply_to": _mask_address(reply_to_raw) if reply_to_raw else "",
            "reply_to_domain": reply_dom,
            "return_path": _mask_address(return_path_raw) if return_path_raw else "",
            "return_path_domain": ret_dom,
            "failed_auth": failed_checks,
        },
        "subject": subject,
        "body_text": body_text,
        "extracted_urls": extracted_urls,
    }

