"""Youth, student, and senior threat coercion taxonomy.

Detects structural manipulation tactics that persist even in AI-polished phishing
and scam messages where traditional spelling/grammar heuristics fail.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CoercionSpan:
    start: int
    end: int
    category: str
    label: str
    matched_text: str
    explanation: str
    weight: float


@dataclass(frozen=True)
class _Rule:
    category: str
    label: str
    weight: float
    explanation: str
    pattern: re.Pattern[str]


_RULES: tuple[_Rule, ...] = (
    _Rule(
        category="urgency_countdown",
        label="Artificial Urgency / Countdown",
        weight=0.22,
        explanation="Pressures immediate action before a fake deadline so you skip checking safely.",
        pattern=re.compile(
            r"\b(?:within\s+\d+\s+(?:hours?|minutes?|hrs?|mins?)|"
            r"final\s+(?:notice|warning|reminder)|"
            r"immediate(?:ly)?\s+(?:action|response|verification)|"
            r"(?:account|access|aid|eligibility)\s+(?:will\s+be\s+)?(?:suspended|locked|terminated|forfeited|revoked)|"
            r"expires?\s+(?:today|tonight|soon)|act\s+now|urgent\s+security\s+alert)\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        category="credential_otp_harvest",
        label="Credential / 2FA / Identity Harvest",
        weight=0.28,
        explanation="Attempts to collect logins, 2FA/OTP codes, SSNs, or banking credentials.",
        pattern=re.compile(
            r"\b(?:verify\s+your\s+(?:account|identity|login|password|ssn|bank)|"
            r"confirm\s+your\s+(?:password|pin|ssn|social\s+security|credentials|card)|"
            r"share\s+(?:the\s+)?(?:6-digit|verification|otp|one-time)\s+code|"
            r"send\s+(?:me\s+)?(?:your\s+)?(?:code|password|pin|routing\s+number)|"
            r"reset\s+your\s+password\s+below|unauthorized\s+sign-?in\s+detected)\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        category="financial_payment_trap",
        label="Advance-Fee / Gift-Card / Check Trap",
        weight=0.34,
        explanation="Requests untraceable payments (gift cards, crypto, Zelle/Venmo) or upfront fees.",
        pattern=re.compile(
            r"\b(?:gift\s*cards?|apple\s*pay\s+card|steam\s+card|"
            r"(?:bitcoin|btc|usdt|ethereum|crypto\s*wallet)|"
            r"(?:processing|registration|shipping|release|tax)\s+fee|"
            r"(?:deposit\s+(?:this|the)\s+check|mobile\s+check\s+deposit)|"
            r"keep\s+\$?\d+\s+(?:and\s+)?send\s+(?:the\s+)?rest|"
            r"(?:zelle|venmo|cash\s*app|wire\s+transfer)\s+(?:back|immediately|now))\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        category="youth_student_bait",
        label="Student / Scholarship / Youth Bait",
        weight=0.28,
        explanation="Targets high school/college students via fake scholarships, FAFSA, internships, or gaming perks.",
        pattern=re.compile(
            r"\b(?:(?:fafsa|federal\s+student\s+aid|scholarship|tuition\s+grant)\s+(?:winner|disbursement|verification|fee|claim)|"
            r"(?:remote|part-time)\s+(?:personal\s+assistant|data\s+entry)\s+\$?\d{3,4}\s*/\s*week|"
            r"free\s+(?:discord\s+nitro|robux|steam\s+gift)|"
            r"school\s+portal\s+(?:deactivation|suspension)|"
            r"claim\s+your\s+(?:student|scholarship)\s+(?:award|grant))\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        category="coercion_sextortion",
        label="Blackmail / Extortion Threat",
        weight=0.45,
        explanation="Uses intimidation, fabricated leaks, or arrest threats to coerce payment or silence.",
        pattern=re.compile(
            r"\b(?:(?:send|pay)\s+\$?\d+\s+or\s+i\s+(?:will\s+)?(?:send|post|leak|share)|"
            r"screenshots?\s+(?:to|with)\s+(?:all\s+)?your\s+(?:friends|family|school|followers)|"
            r"(?:warrant|arrest|federal\s+charges)\s+(?:has\s+been\s+)?issued|"
            r"avoid\s+(?:public\s+exposure|law\s+enforcement)\s+by\s+paying)\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        category="authority_impersonation",
        label="Authority / Brand Impersonation Claim",
        weight=0.20,
        explanation="Claims official status (IRS, FBI, school IT, bank fraud team) to manufacture trust.",
        pattern=re.compile(
            r"\b(?:irs\s+(?:tax|agent|notice)|fbi\s+cyber|social\s+security\s+administration|"
            r"fraud\s+prevention\s+department|security\s+operations\s+team|"
            r"federal\s+student\s+aid\s+office|university\s+it\s+helpdesk)\b",
            re.IGNORECASE,
        ),
    ),
)

ALL_CATEGORIES: tuple[str, ...] = tuple(dict.fromkeys(r.category for r in _RULES))


def analyze_coercion(text: str) -> dict[str, object]:
    """Analyze text for psychological coercion, youth/senior scam vectors, and span evidence."""
    if not text:
        return {
            "coercion_score": 0.0,
            "category_scores": {cat: 0.0 for cat in ALL_CATEGORIES},
            "spans": [],
            "features": {f"coercion_{cat}": 0.0 for cat in ALL_CATEGORIES}
            | {"coercion_total_hits": 0.0, "coercion_unique_categories": 0.0},
        }

    spans: list[CoercionSpan] = []
    category_scores: dict[str, float] = {cat: 0.0 for cat in ALL_CATEGORIES}

    for rule in _RULES:
        for match in rule.pattern.finditer(text):
            spans.append(
                CoercionSpan(
                    start=match.start(),
                    end=match.end(),
                    category=rule.category,
                    label=rule.label,
                    matched_text=match.group(0),
                    explanation=rule.explanation,
                    weight=rule.weight,
                )
            )
            category_scores[rule.category] = min(1.0, category_scores[rule.category] + rule.weight)

    spans.sort(key=lambda s: (s.start, -s.weight))

    # Deduplicate overlapping spans, preserving highest-weight match
    filtered_spans: list[CoercionSpan] = []
    last_end = -1
    for sp in spans:
        if sp.start >= last_end:
            filtered_spans.append(sp)
            last_end = sp.end

    total_weight = sum(category_scores.values())
    active_categories = sum(1 for v in category_scores.values() if v > 0)
    # Multi-vector attacks compound risk non-linearly
    combo_bonus = 0.12 * max(0, active_categories - 1)
    coercion_score = min(0.99, 1.0 - math.exp(-1.15 * (total_weight + combo_bonus))) if total_weight > 0 else 0.0

    features = {f"coercion_{cat}": round(val, 4) for cat, val in category_scores.items()}
    features["coercion_total_hits"] = float(len(filtered_spans))
    features["coercion_unique_categories"] = float(active_categories)

    return {
        "coercion_score": round(coercion_score, 4),
        "category_scores": {k: round(v, 4) for k, v in category_scores.items()},
        "spans": [asdict(s) for s in filtered_spans],
        "features": features,
    }
