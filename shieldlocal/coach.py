"""Safe action playbook and optional localhost-only LLM explanation coach.

Strict privacy/security rules:
- Never connects to external cloud APIs.
- Any optional LLM endpoint must resolve strictly to 127.0.0.1 or localhost.
- Receives only PII-redacted text and structured analysis summaries.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

_PLAYBOOKS: dict[str, dict[str, object]] = {
    "homoglyph_or_brand_spoof": {
        "headline": "Deceptive Lookalike Domain — Do Not Click or Log In",
        "actions": [
            "Close the link immediately; the domain visually imitates an official organization.",
            "Open a new browser tab and type the real website yourself (or use a saved bookmark).",
            "If you already typed a password there, change your password immediately and enable 2FA.",
        ],
    },
    "email_header_spoof": {
        "headline": "Spoofed Email Headers / Failed Authentication — Do Not Reply",
        "actions": [
            "The visible From name or address does not match the Reply-To / Return-Path or failed SPF/DKIM/DMARC.",
            "Do not hit Reply—contact the organization using their official app or bookmarked portal.",
        ],
    },
    "coercion_sextortion": {
        "headline": "Extortion / Blackmail Attempt — Do Not Pay or Reply",
        "actions": [
            "Do NOT send money, gift cards, or cryptocurrency—paying almost always triggers more demands.",
            "Screenshot the message and block the sender without replying.",
            "Talk to a trusted parent, school counselor, or report to NCMEC Take It Down / FBI IC3 if under 18.",
        ],
    },
    "youth_student_bait": {
        "headline": "Likely Student / Scholarship / Youth Scam",
        "actions": [
            "Legitimate FAFSA and national scholarships never charge upfront processing fees or gift cards.",
            "Verify financial aid strictly at studentaid.gov or through your high school counseling office.",
            "Never deposit a check from a 'remote employer' and send part of it back via Zelle/Venmo.",
        ],
    },
    "financial_payment_trap": {
        "headline": "High-Risk Payment Trap Detected",
        "actions": [
            "Never pay government agencies, banks, or employers with gift cards, wire transfers, or crypto.",
            "Refuse requests to transfer back money from a newly deposited check—checks can bounce weeks later.",
        ],
    },
    "credential_otp_harvest": {
        "headline": "Credential / 2FA Code Harvesting Risk",
        "actions": [
            "Never share 6-digit verification codes, PINs, or passwords with anyone who contacted you first.",
            "Call the organization using the phone number on the back of your card or official website.",
        ],
    },
    "suspicious_url": {
        "headline": "Suspicious Link — Verify Before Opening",
        "actions": [
            "Avoid entering personal data on unfamiliar or disposable free-hosting domains.",
            "Navigate manually to the official homepage instead of following links inside unexpected messages.",
        ],
    },
    "general": {
        "headline": "Verification Guidance",
        "actions": [
            "A Low Risk score reduces obvious phishing indicators but is never a 100% guarantee.",
            "Still double-check unexpected requests for money, logins, or sensitive files via an official channel.",
        ],
    },
}


def build_playbook(analysis: dict[str, object]) -> dict[str, object]:
    threat = str(analysis.get("primary_threat", "general"))
    playbook = _PLAYBOOKS.get(threat, _PLAYBOOKS["general"])
    verdict_level = str(analysis.get("verdict_level", "low"))

    # Add anti-false-reassurance reminder on every verdict
    guardrail = (
        "Safety Note: ShieldLocal analyzed this completely offline without opening the link. "
        "Automated tools cannot guarantee 100% safety—always verify unexpected financial or login requests directly."
    )
    if verdict_level == "low":
        headline = "No Major Phishing Patterns Flagged — Still Verify Unexpected Requests"
        actions = _PLAYBOOKS["general"]["actions"]
    else:
        headline = str(playbook["headline"])
        actions = list(playbook["actions"])

    return {
        "headline": headline,
        "actions": actions,
        "guardrail": guardrail,
    }


def validate_localhost_endpoint(endpoint: str) -> str:
    """Allow strictly localhost / 127.0.0.1 HTTP endpoints to prevent external data leaks or SSRF."""
    parsed = urlparse(endpoint.strip())
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("Local LLM coach must use http://127.0.0.1:<port> or http://localhost:<port>.")
    return endpoint.strip()


def optional_local_llm_explain(
    analysis: dict[str, object],
    endpoint: str = "http://127.0.0.1:1234/v1/chat/completions",
    model_name: str = "local-model",
) -> dict[str, object]:
    """Optionally ask a locally running OpenAI-compatible server (e.g., LM Studio) for plain-English advice."""
    safe_url = validate_localhost_endpoint(endpoint)
    prompt_context = {
        "verdict": analysis.get("verdict"),
        "risk_score": analysis.get("risk_score"),
        "masked_text": analysis.get("pii_redaction", {}).get("masked_text", ""),
        "url_flags": [
            [f.get("label") for f in u.get("flags", [])]
            for u in analysis.get("urls", [])
        ],
        "coercion_hits": [s.get("label") for s in analysis.get("coercion", {}).get("spans", [])],
    }
    body = json.dumps(
        {
            "model": model_name,
            "temperature": 0.2,
            "max_tokens": 180,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an on-device digital safety coach for teens and families. Give 3 short, practical bullet points explaining why this item is risky or safe without fabricating facts.",
                },
                {"role": "user", "content": json.dumps(prompt_context)},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        safe_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            text = payload["choices"][0]["message"]["content"].strip()
            return {"used_local_llm": True, "explanation": text}
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError) as exc:
        return {
            "used_local_llm": False,
            "explanation": f"Local LLM unavailable ({type(exc).__name__}); using deterministic safety playbook.",
        }
