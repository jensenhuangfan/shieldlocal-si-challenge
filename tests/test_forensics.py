"""Unit tests for on-device PII redaction, URL/homoglyph forensics, and coercion taxonomy."""

from __future__ import annotations

from shieldlocal.coercion_taxonomy import analyze_coercion
from shieldlocal.email_forensics import looks_like_raw_email, parse_and_inspect_email
from shieldlocal.pii import redact_pii
from shieldlocal.url_forensics import analyze_url, defang_url, extract_urls


def test_pii_redaction_masks_sensitive_entities_and_preserves_urls() -> None:
    sample = (
        "Student ID #991234: call (555) 867-5309 or email jane.doe@school.edu. "
        "SSN 123-45-6789 card 4532 0151 1283 0366 at https://studentaid.gov/h/apply-for-aid/fafsa"
    )
    res = redact_pii(sample, preserve_urls=True)
    assert "123-45-6789" not in res.masked_text
    assert "4532 0151 1283 0366" not in res.masked_text
    assert "867-5309" not in res.masked_text
    assert "jane.doe@school.edu" not in res.masked_text
    assert "991234" not in res.masked_text
    assert "https://studentaid.gov/h/apply-for-aid/fafsa" in res.masked_text
    assert res.total_redacted == 5


def test_cyrillic_homoglyph_and_punycode_detection() -> None:
    res = analyze_url("https://\u0430pple.com/account/verify")
    assert len(res.homoglyph_hits) == 1
    assert res.homoglyph_hits[0].codepoint == "U+0430"
    assert res.ascii_skeleton_host == "apple.com"
    assert res.typosquat_match is not None
    assert res.typosquat_match["brand_domain"] == "apple.com"
    assert res.forensic_score >= 0.70

    puny = analyze_url("https://xn--pple-43d.com/login")
    assert puny.has_punycode is True
    assert puny.decoded_host != puny.host
    assert len(puny.homoglyph_hits) >= 1


def test_brand_in_subdomain_and_obfuscated_ip() -> None:
    sub = analyze_url("https://discord.com.gift-claim-auth.top/login")
    assert sub.typosquat_match is not None
    assert sub.typosquat_match["brand_domain"] == "discord.com"
    assert sub.typosquat_match["kind"] == "brand_in_subdomain"

    ip_res = analyze_url("http://paypal.com@198.51.100.42:8080/webscr/login")
    assert ip_res.is_ip_host is True
    codes = {f.code for f in ip_res.flags}
    assert "RAW_IP_HOST" in codes
    assert "USERINFO_AT_TRICK" in codes


def test_legitimate_deep_links_stay_low_forensic_risk() -> None:
    for safe_url in (
        "https://studentaid.gov/h/apply-for-aid/fafsa",
        "https://orise.orau.gov/si-challenge/about/index.html",
        "https://apstudents.collegeboard.org/courses/ap-computer-science-principles",
    ):
        res = analyze_url(safe_url)
        assert not res.homoglyph_hits
        assert res.typosquat_match is None
        assert res.forensic_score < 0.25


def test_extract_urls_and_coercion_spans() -> None:
    msg = (
        "Final notice: verify your account within 12 hours or lose your scholarship award. "
        "Send $45 in gift cards via https://national-merit-claim.xyz/award."
    )
    urls = extract_urls(msg)
    assert urls == ["https://national-merit-claim.xyz/award"]

    coercion = analyze_coercion(msg)
    assert coercion["coercion_score"] >= 0.55
    cats = {sp["category"] for sp in coercion["spans"]}
    assert "urgency_countdown" in cats
    assert "financial_payment_trap" in cats


def test_url_defanging_and_email_header_spoofing() -> None:
    assert defang_url("https://\u0430pple.com/verify") == "hxxps://\u0430pple[.]com/verify"
    assert defang_url("http://evil.top/login") == "hxxp://evil[.]top/login"

    raw_eml = (
        "From: Chase Fraud Prevention <security@chase.com>\n"
        "Reply-To: support@chase-verify.top\n"
        "Return-Path: bounce@mailer-alert.xyz\n"
        "Authentication-Results: spf=fail dkim=fail dmarc=fail\n"
        "Subject: Account Alert\n\n"
        "Verify at https://chase-fraud-alert.firebaseapp.com/unlock\n"
    )
    assert looks_like_raw_email(raw_eml) is True
    res = parse_and_inspect_email(raw_eml)
    codes = {f["code"] for f in res["flags"]}
    assert "REPLY_TO_MISMATCH" in codes
    assert "RETURN_PATH_MISMATCH" in codes
    assert "AUTH_HEADER_FAILURE" in codes
    assert res["header_score"] >= 0.70
    assert "https://chase-fraud-alert.firebaseapp.com/unlock" in res["extracted_urls"]

