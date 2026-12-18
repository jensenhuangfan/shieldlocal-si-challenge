"""On-device PII redaction utilities.

Masks personal identifiers locally before analysis logging or optional local coaching
so sensitive student or family information is never stored or transmitted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)")
_STUDENT_ID_RE = re.compile(r"\b(?:student\s*id|id\s*#|sid)\s*[:#]?\s*\d{5,10}\b", re.IGNORECASE)


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


@dataclass(frozen=True)
class PiiRedactionResult:
    masked_text: str
    counts: dict[str, int]
    total_redacted: int


def redact_pii(text: str, preserve_urls: bool = True) -> PiiRedactionResult:
    """Mask SSNs, payment cards, phone numbers, emails, and student IDs in text."""
    if not text:
        return PiiRedactionResult(masked_text="", counts={}, total_redacted=0)

    counts: dict[str, int] = {
        "ssn": 0,
        "payment_card": 0,
        "phone": 0,
        "email": 0,
        "student_id": 0,
    }

    # Preserve URL tokens when requested so URL forensics can still inspect domains/paths.
    url_placeholders: dict[str, str] = {}
    working = text
    if preserve_urls:
        url_pattern = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)

        def _stash_url(match: re.Match[str]) -> str:
            token = f"__URL_TOKEN_{len(url_placeholders)}__"
            url_placeholders[token] = match.group(0)
            return token

        working = url_pattern.sub(_stash_url, working)

    def _mask_ssn(match: re.Match[str]) -> str:
        counts["ssn"] += 1
        return "***-**-****"

    def _mask_card(match: re.Match[str]) -> str:
        digits = re.sub(r"[^0-9]", "", match.group(0))
        if _luhn_valid(digits):
            counts["payment_card"] += 1
            return f"****-****-****-{digits[-4:]}"
        return match.group(0)

    def _mask_phone(match: re.Match[str]) -> str:
        digits = re.sub(r"[^0-9]", "", match.group(0))
        if len(digits) >= 10:
            counts["phone"] += 1
            return f"***-***-{digits[-4:]}"
        return match.group(0)

    def _mask_email(match: re.Match[str]) -> str:
        counts["email"] += 1
        local, _, domain = match.group(0).partition("@")
        prefix = local[:1] + "***" if local else "***"
        return f"{prefix}@{domain}"

    def _mask_student_id(match: re.Match[str]) -> str:
        counts["student_id"] += 1
        return "[STUDENT_ID_REDACTED]"

    working = _SSN_RE.sub(_mask_ssn, working)
    working = _CARD_RE.sub(_mask_card, working)
    working = _PHONE_RE.sub(_mask_phone, working)
    working = _EMAIL_RE.sub(_mask_email, working)
    working = _STUDENT_ID_RE.sub(_mask_student_id, working)

    for token, original_url in url_placeholders.items():
        working = working.replace(token, original_url)

    non_zero = {k: v for k, v in counts.items() if v > 0}
    return PiiRedactionResult(
        masked_text=working,
        counts=non_zero,
        total_redacted=sum(non_zero.values()),
    )
