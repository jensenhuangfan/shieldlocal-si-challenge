"""Zero-network static URL forensics, Punycode/IDN homoglyph inspection, and typosquatting detector.

Never performs DNS lookups or HTTP requests on untrusted URLs so tracking pixels
and drive-by payloads are never triggered during analysis.
"""

from __future__ import annotations

import ipaddress
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from urllib.parse import unquote, urlparse

# Confusable characters frequently abused in IDN homoglyph spoofing (Cyrillic, Greek, Latin lookalikes).
CONFUSABLE_MAP: dict[str, tuple[str, str]] = {
    "\u0430": ("a", "Cyrillic Small Letter A"),
    "\u0410": ("A", "Cyrillic Capital Letter A"),
    "\u0435": ("e", "Cyrillic Small Letter Ie"),
    "\u0415": ("E", "Cyrillic Capital Letter Ie"),
    "\u0456": ("i", "Cyrillic Small Letter Byelorussian-Ukrainian I"),
    "\u0406": ("I", "Cyrillic Capital Letter Byelorussian-Ukrainian I"),
    "\u043e": ("o", "Cyrillic Small Letter O"),
    "\u041e": ("O", "Cyrillic Capital Letter O"),
    "\u0440": ("p", "Cyrillic Small Letter Er"),
    "\u0420": ("P", "Cyrillic Capital Letter Er"),
    "\u0441": ("c", "Cyrillic Small Letter Es"),
    "\u0421": ("C", "Cyrillic Capital Letter Es"),
    "\u0443": ("y", "Cyrillic Small Letter U"),
    "\u0445": ("x", "Cyrillic Small Letter Ha"),
    "\u0425": ("X", "Cyrillic Capital Letter Ha"),
    "\u0455": ("s", "Cyrillic Small Letter Dze"),
    "\u0458": ("j", "Cyrillic Small Letter Je"),
    "\u04bb": ("h", "Cyrillic Small Letter Shha"),
    "\u0501": ("d", "Cyrillic Small Letter Komi De"),
    "\u0475": ("v", "Cyrillic Small Letter Izhitsa"),
    "\u0412": ("B", "Cyrillic Capital Letter Ve"),
    "\u041c": ("M", "Cyrillic Capital Letter Em"),
    "\u041d": ("H", "Cyrillic Capital Letter En"),
    "\u0422": ("T", "Cyrillic Capital Letter Te"),
    "\u041a": ("K", "Cyrillic Capital Letter Ka"),
    "\u03b1": ("a", "Greek Small Letter Alpha"),
    "\u03b5": ("e", "Greek Small Letter Epsilon"),
    "\u03b9": ("i", "Greek Small Letter Iota"),
    "\u03bf": ("o", "Greek Small Letter Omicron"),
    "\u03c1": ("p", "Greek Small Letter Rho"),
    "\u03c5": ("u", "Greek Small Letter Upsilon"),
    "\u03c7": ("x", "Greek Small Letter Chi"),
    "\u03ba": ("k", "Greek Small Letter Kappa"),
    "\u03bd": ("v", "Greek Small Letter Nu"),
    "\u0391": ("A", "Greek Capital Letter Alpha"),
    "\u0392": ("B", "Greek Capital Letter Beta"),
    "\u0395": ("E", "Greek Capital Letter Epsilon"),
    "\u039f": ("O", "Greek Capital Letter Omicron"),
    "\u03a1": ("P", "Greek Capital Letter Rho"),
    "\u0131": ("i", "Latin Small Letter Dotless I"),
    "\u0261": ("g", "Latin Small Letter Script G"),
}

PROTECTED_DOMAINS: tuple[str, ...] = (
    # Education, Federal Aid & Government
    "studentaid.gov",
    "fafsa.gov",
    "ed.gov",
    "collegeboard.org",
    "commonapp.org",
    "act.org",
    "irs.gov",
    "ssa.gov",
    "usa.gov",
    "usps.com",
    # Banking & Payments
    "paypal.com",
    "venmo.com",
    "cash.app",
    "zellepay.com",
    "chase.com",
    "bankofamerica.com",
    "wellsfargo.com",
    "citibank.com",
    "capitalone.com",
    "americanexpress.com",
    "discover.com",
    "coinbase.com",
    # Tech, School Portals & Social Platforms
    "google.com",
    "accounts.google.com",
    "microsoft.com",
    "login.microsoftonline.com",
    "apple.com",
    "icloud.com",
    "github.com",
    "discord.com",
    "instagram.com",
    "snapchat.com",
    "tiktok.com",
    "roblox.com",
    "steampowered.com",
    "netflix.com",
    "amazon.com",
    "linkedin.com",
    "zoom.us",
    "instructure.com",
    "clever.com",
    # Delivery & Retail
    "ups.com",
    "fedex.com",
    "dhl.com",
    "walmart.com",
    "target.com",
)

SHORTENER_DOMAINS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rebrand.ly",
        "cutt.ly",
        "shorturl.at",
        "rb.gy",
        "t.ly",
    }
)

RISKY_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "top",
        "xyz",
        "click",
        "link",
        "work",
        "zip",
        "mov",
        "loan",
        "win",
        "icu",
        "buzz",
        "rest",
        "shop",
        "online",
        "support",
        "info",
    }
)

SHARED_HOSTING_DOMAINS: frozenset[str] = frozenset(
    {
        "web.app",
        "firebaseapp.com",
        "weeblysite.com",
        "pantheonsite.io",
        "repl.co",
        "blogspot.com",
        "wixsite.com",
        "pages.dev",
        "workers.dev",
        "vercel.app",
        "netlify.app",
        "duckdns.org",
        "ngrok-free.app",
        "herokuapp.com",
    }
)

MULTI_PART_SUFFIXES: frozenset[str] = frozenset(
    {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "edu.au", "co.jp", "com.br", "co.in"}
)

CREDENTIAL_PATH_WORDS: frozenset[str] = frozenset(
    {
        "login",
        "signin",
        "verify",
        "update",
        "secure",
        "account",
        "confirm",
        "password",
        "unlock",
        "suspend",
        "billing",
        "wallet",
        "claim",
        "award",
        "fafsa",
        "scholarship",
        "auth",
        "oauth",
        "webscr",
    }
)

_URL_EXTRACT_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\)\]]+|"
    r"\b(?:[a-zA-Z0-9\u0080-\uffff-]+\.)+(?:com|org|net|edu|gov|io|co|us|uk|ca|info|xyz|top|click|ly|app|me)\b(?:/[^\s<>\"'\)\]]*)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HomoglyphHit:
    index: int
    char: str
    codepoint: str
    script_name: str
    looks_like: str


@dataclass(frozen=True)
class UrlRiskFlag:
    code: str
    severity: str
    label: str
    detail: str
    weight: float


@dataclass
class UrlForensicResult:
    raw_url: str
    normalized_url: str
    scheme: str
    host: str
    decoded_host: str
    registrable_domain: str
    subdomains: str
    tld: str
    is_ip_host: bool
    is_shortener: bool
    has_punycode: bool
    homoglyph_hits: list[HomoglyphHit]
    ascii_skeleton_host: str
    typosquat_match: dict[str, object] | None
    flags: list[UrlRiskFlag]
    features: dict[str, float]
    forensic_score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_url": self.raw_url,
            "defanged_url": defang_url(self.raw_url),
            "normalized_url": self.normalized_url,
            "scheme": self.scheme,
            "host": self.host,
            "decoded_host": self.decoded_host,
            "registrable_domain": self.registrable_domain,
            "subdomains": self.subdomains,
            "tld": self.tld,
            "is_ip_host": self.is_ip_host,
            "is_shortener": self.is_shortener,
            "has_punycode": self.has_punycode,
            "homoglyph_hits": [asdict(h) for h in self.homoglyph_hits],
            "ascii_skeleton_host": self.ascii_skeleton_host,
            "typosquat_match": self.typosquat_match,
            "flags": [asdict(f) for f in self.flags],
            "features": self.features,
            "forensic_score": round(self.forensic_score, 4),
        }


def extract_urls(text: str) -> list[str]:
    """Extract unique candidate URLs from message text while preserving order."""
    if not text:
        return []
    seen: set[str] = set()
    urls: list[str] = []
    for match in _URL_EXTRACT_RE.finditer(text):
        candidate = match.group(0).rstrip(".,;:!?")
        if candidate and candidate not in seen:
            seen.add(candidate)
            urls.append(candidate)
    return urls


def defang_url(raw_url: str) -> str:
    """Convert a clickable URL into a non-clickable defanged representation (hxxps://...)."""
    if not raw_url:
        return ""
    defanged = re.sub(r"^https://", "hxxps://", raw_url.strip(), flags=re.IGNORECASE)
    defanged = re.sub(r"^http://", "hxxp://", defanged, flags=re.IGNORECASE)
    if "://" in defanged:
        scheme_part, rest = defanged.split("://", 1)
        host_part, sep, tail = rest.partition("/")
        return f"{scheme_part}://{host_part.replace('.', '[.]')}{sep}{tail}"
    return defanged.replace(".", "[.]")


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((cnt / length) * math.log2(cnt / length) for cnt in counts.values())


def damerau_levenshtein(a: str, b: str) -> int:
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + cost)
    return dp[la][lb]


def _decode_idna_host(host: str) -> tuple[str, bool]:
    has_punycode = "xn--" in host.lower()
    if not has_punycode:
        return host, False
    decoded_labels: list[str] = []
    for label in host.split("."):
        if label.lower().startswith("xn--"):
            try:
                decoded_labels.append(label.encode("ascii").decode("idna"))
            except UnicodeError:
                decoded_labels.append(label)
        else:
            decoded_labels.append(label)
    return ".".join(decoded_labels), True


def _detect_homoglyphs(decoded_host: str) -> tuple[list[HomoglyphHit], str]:
    hits: list[HomoglyphHit] = []
    skeleton_chars: list[str] = []
    for idx, ch in enumerate(decoded_host):
        if ch in CONFUSABLE_MAP:
            looks_like, desc = CONFUSABLE_MAP[ch]
            hits.append(
                HomoglyphHit(
                    index=idx,
                    char=ch,
                    codepoint=f"U+{ord(ch):04X}",
                    script_name=desc,
                    looks_like=looks_like,
                )
            )
            skeleton_chars.append(looks_like)
        elif ord(ch) > 127 and ch != ".":
            nfkc = unicodedata.normalize("NFKC", ch)
            looks_like = nfkc if nfkc.isascii() else "?"
            name = unicodedata.name(ch, "Non-ASCII Unicode Character")
            hits.append(
                HomoglyphHit(
                    index=idx,
                    char=ch,
                    codepoint=f"U+{ord(ch):04X}",
                    script_name=name,
                    looks_like=looks_like,
                )
            )
            skeleton_chars.append(looks_like)
        else:
            skeleton_chars.append(ch)
    return hits, "".join(skeleton_chars)


def _split_domain(host: str) -> tuple[str, str, str]:
    clean = host.strip(".").lower()
    if not clean:
        return "", "", ""
    parts = clean.split(".")
    if len(parts) <= 1:
        return clean, "", clean
    last_two = ".".join(parts[-2:])
    if last_two in MULTI_PART_SUFFIXES and len(parts) >= 3:
        registrable = ".".join(parts[-3:])
        subdomains = ".".join(parts[:-3])
        tld = last_two
    else:
        registrable = last_two
        subdomains = ".".join(parts[:-2])
        tld = parts[-1]
    return registrable, subdomains, tld


def _is_ip_address(host: str) -> bool:
    stripped = host.strip("[]")
    try:
        ipaddress.ip_address(stripped)
        return True
    except ValueError:
        pass
    # Catch obfuscated numeric/hex IPv4 forms like 0x7f.0.0.1 or 2130706433
    if stripped.isdigit():
        return True
    if re.fullmatch(r"(?:0x[0-9a-fA-F]+|0[0-7]+|\d+)(?:\.(?:0x[0-9a-fA-F]+|0[0-7]+|\d+)){3}", stripped):
        return True
    return False


def _ascii_leet_normalize(label: str) -> str:
    return (
        label.replace("0", "o")
        .replace("1", "l")
        .replace("3", "e")
        .replace("5", "s")
        .replace("rn", "m")
        .replace("vv", "w")
    )


def _check_typosquatting(
    registrable_domain: str,
    subdomains: str,
    ascii_skeleton_host: str,
    homoglyph_hits: list[HomoglyphHit],
) -> dict[str, object] | None:
    if not registrable_domain:
        return None

    reg_skel, _, _ = _split_domain(ascii_skeleton_host)
    reg_label = registrable_domain.split(".")[0]
    reg_skel_label = reg_skel.split(".")[0]

    # Normalize exact root domains for protected brands
    brand_roots = {b if b.count(".") == 1 else ".".join(b.split(".")[-2:]) for b in PROTECTED_DOMAINS}

    if homoglyph_hits and reg_skel in brand_roots:
        return {
            "brand_domain": reg_skel,
            "edit_distance": 0,
            "kind": "unicode_homoglyph",
        }

    # Brand-in-subdomain spoofing (e.g., paypal.com.security-check.top or studentaid.gov.verify-login.xyz)
    host_lower = f"{subdomains}.{registrable_domain}".strip(".")
    for brand in brand_roots:
        brand_name = brand.split(".")[0]
        if registrable_domain != brand and brand_name in subdomains.lower().replace("-", "."):
            if len(brand_name) >= 4:
                return {
                    "brand_domain": brand,
                    "edit_distance": 0,
                    "kind": "brand_in_subdomain",
                }
        if registrable_domain != brand and brand_name in reg_label and reg_label != brand_name:
            # e.g., paypal-verify-account.com or studentaid-award.top
            if f"{brand_name}-" in reg_label or f"-{brand_name}" in reg_label or (
                len(brand_name) >= 5 and any(kw in reg_label for kw in ("verify", "secure", "login", "alert", "support", "update", "claim", "award"))
            ):
                return {
                    "brand_domain": brand,
                    "edit_distance": 0,
                    "kind": "brand_combo_squatting",
                }

    # Edit distance / l33t substitution typosquatting (e.g., paypa1.com, micros0ft.com, studenta1d.gov)
    if registrable_domain not in brand_roots and registrable_domain != "github.io":
        leet_label = _ascii_leet_normalize(reg_skel_label)
        best_match: dict[str, object] | None = None
        best_dist = 99
        for brand in brand_roots:
            brand_label = brand.split(".")[0]
            if len(brand_label) < 4:
                continue
            threshold = 1 if len(brand_label) <= 6 else 2
            if abs(len(reg_skel_label) - len(brand_label)) > threshold + 1:
                continue
            dist_raw = (
                99
                if abs(len(reg_skel_label) - len(brand_label)) > threshold
                else damerau_levenshtein(reg_skel_label, brand_label)
            )
            leet_dist = (
                99
                if abs(len(leet_label) - len(brand_label)) > threshold
                else damerau_levenshtein(leet_label, brand_label)
            )
            dist = min(dist_raw, leet_dist)
            if dist <= threshold and dist < best_dist:
                best_dist = dist
                best_match = {
                    "brand_domain": brand,
                    "edit_distance": dist,
                    "kind": "unicode_homoglyph_typosquat" if homoglyph_hits else "ascii_typosquat",
                }
        if best_match:
            return best_match

    # Extra check: any substring brand impersonation inside full host with hyphenated security terms
    if host_lower and not any(host_lower == b or host_lower.endswith("." + b) for b in brand_roots):
        for brand in brand_roots:
            brand_name = brand.split(".")[0]
            if len(brand_name) >= 5 and brand_name in host_lower and any(w in host_lower for w in ("login", "verify", "secure", "account", "claim")):
                return {
                    "brand_domain": brand,
                    "edit_distance": 0,
                    "kind": "brand_combo_squatting",
                }

    return None


def analyze_url(raw_url: str) -> UrlForensicResult:
    """Inspect a single URL completely offline using lexical, IDN, and domain-spoofing forensics."""
    cleaned = unquote(raw_url.strip())
    has_scheme = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned))
    normalized = cleaned if has_scheme else f"http://{cleaned}"
    parsed = urlparse(normalized)

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    has_at_userinfo = "@" in netloc
    host_port = netloc.rsplit("@", 1)[-1]
    if host_port.startswith("["):
        host = host_port.split("]")[0] + "]"
    else:
        host = host_port.split(":")[0]
    host_lower = host.lower()

    decoded_host, has_punycode = _decode_idna_host(host_lower)
    homoglyph_hits, ascii_skeleton = _detect_homoglyphs(decoded_host)
    is_ip = _is_ip_address(host_lower)

    if is_ip:
        registrable, subdomains, tld = host_lower, "", ""
    else:
        registrable, subdomains, tld = _split_domain(decoded_host)

    is_shortener = registrable in SHORTENER_DOMAINS
    is_shared_hosting = registrable in SHARED_HOSTING_DOMAINS or any(
        decoded_host.endswith("." + sh) for sh in SHARED_HOSTING_DOMAINS
    )
    typosquat_match = None if is_ip else _check_typosquatting(registrable, subdomains, ascii_skeleton, homoglyph_hits)
    brand_roots = {b if b.count(".") == 1 else ".".join(b.split(".")[-2:]) for b in PROTECTED_DOMAINS}
    is_official_protected = (
        (not is_ip)
        and (registrable in brand_roots)
        and (not homoglyph_hits)
        and (not has_punycode)
        and (not has_at_userinfo)
    )

    path_query = f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path
    path_lower = path_query.lower()
    cred_hits = sum(1 for kw in CREDENTIAL_PATH_WORDS if kw in path_lower or kw in subdomains)

    subdomain_count = len([p for p in subdomains.split(".") if p]) if subdomains else 0
    hyphen_count = host_lower.count("-")
    digit_ratio = sum(c.isdigit() for c in host_lower) / max(len(host_lower), 1)
    url_len = len(cleaned)
    host_entropy = shannon_entropy(host_lower.replace(".", ""))
    has_non_std_port = ":" in host_port and not host_port.startswith("[") and host_port.split(":")[-1] not in ("80", "443")

    flags: list[UrlRiskFlag] = []
    if homoglyph_hits:
        sample = ", ".join(f"'{h.char}' ({h.codepoint} -> '{h.looks_like}')" for h in homoglyph_hits[:3])
        flags.append(
            UrlRiskFlag(
                code="UNICODE_HOMOGLYPH",
                severity="critical",
                label="Unicode Homoglyph Spoofing Detected",
                detail=f"Domain contains non-ASCII lookalike characters: {sample}.",
                weight=0.55,
            )
        )
    if has_punycode:
        flags.append(
            UrlRiskFlag(
                code="PUNYCODE_IDN",
                severity="high",
                label="Internationalized Punycode Domain (xn--)",
                detail=f"Raw host '{host_lower}' decodes to '{decoded_host}', often used to disguise domains.",
                weight=0.25,
            )
        )
    if typosquat_match:
        kind = str(typosquat_match["kind"])
        brand = str(typosquat_match["brand_domain"])
        flags.append(
            UrlRiskFlag(
                code="BRAND_IMPERSONATION",
                severity="critical",
                label=f"Impersonates Protected Brand ({brand})",
                detail=f"Detected {kind.replace('_', ' ')} resembling official domain '{brand}'.",
                weight=0.52,
            )
        )
    if is_ip:
        flags.append(
            UrlRiskFlag(
                code="RAW_IP_HOST",
                severity="high",
                label="Direct IP Address Host",
                detail="Legitimate login or payment portals rarely use raw/obfuscated IP addresses instead of a domain.",
                weight=0.40,
            )
        )
    if has_at_userinfo:
        flags.append(
            UrlRiskFlag(
                code="USERINFO_AT_TRICK",
                severity="high",
                label="Deceptive '@' Redirect Syntax",
                detail="Text before '@' in a URL is ignored by browsers as credentials; real destination is after '@'.",
                weight=0.42,
            )
        )
    if is_shortener:
        flags.append(
            UrlRiskFlag(
                code="URL_SHORTENER",
                severity="medium",
                label="Opaque Shortened URL",
                detail=f"Shortener '{registrable}' hides the true destination without clicking.",
                weight=0.20,
            )
        )
    if tld in RISKY_TLDS:
        flags.append(
            UrlRiskFlag(
                code="RISKY_TLD",
                severity="medium",
                label=f"High-Abuse Top-Level Domain (.{tld})",
                detail=f"The .{tld} extension is disproportionately abused in phishing and scam campaigns.",
                weight=0.16,
            )
        )
    if is_shared_hosting:
        flags.append(
            UrlRiskFlag(
                code="SHARED_HOSTING_SUBDOMAIN",
                severity="low",
                label=f"Disposable / Free App Hosting ({registrable})",
                detail="Free hosting platforms are frequently abused to host disposable phishing clones with valid HTTPS.",
                weight=0.14,
            )
        )
    if subdomain_count >= 3:
        flags.append(
            UrlRiskFlag(
                code="EXCESSIVE_SUBDOMAINS",
                severity="medium",
                label="Deep Subdomain Nesting",
                detail=f"Host has {subdomain_count} subdomain levels ('{subdomains}'), common in phishing cloaking.",
                weight=0.18,
            )
        )
    if cred_hits >= 2:
        flags.append(
            UrlRiskFlag(
                code="CREDENTIAL_KEYWORDS",
                severity="medium",
                label="Credential/Verification Path Keywords",
                detail="URL path/subdomains stack multiple verification/login/award trigger terms.",
                weight=0.16,
            )
        )
    if has_scheme and scheme == "http":
        flags.append(
            UrlRiskFlag(
                code="UNENCRYPTED_HTTP",
                severity="low",
                label="Unencrypted HTTP Scheme",
                detail="Link uses plain HTTP instead of HTTPS.",
                weight=0.08,
            )
        )
    if has_non_std_port:
        flags.append(
            UrlRiskFlag(
                code="NON_STANDARD_PORT",
                severity="medium",
                label="Non-Standard Network Port",
                detail="URL specifies an unusual port number.",
                weight=0.18,
            )
        )

    features: dict[str, float] = {
        "url_length": float(url_len),
        "host_length": float(len(host_lower)),
        "path_length": float(len(path_query)),
        "subdomain_count": float(subdomain_count),
        "hyphen_count": float(hyphen_count),
        "dot_count": float(host_lower.count(".")),
        "digit_count": float(sum(c.isdigit() for c in cleaned)),
        "host_digit_ratio": float(digit_ratio),
        "special_char_count": float(sum(cleaned.count(c) for c in ("?", "=", "&", "%", "_", "@", "~"))),
        "host_entropy": float(host_entropy),
        "is_https": 1.0 if (has_scheme and scheme == "https") else 0.0,
        "is_ip_host": 1.0 if is_ip else 0.0,
        "has_at_symbol": 1.0 if has_at_userinfo else 0.0,
        "has_punycode": 1.0 if has_punycode else 0.0,
        "homoglyph_count": float(len(homoglyph_hits)),
        "is_shortener": 1.0 if is_shortener else 0.0,
        "is_shared_hosting": 1.0 if is_shared_hosting else 0.0,
        "is_official_protected": 1.0 if is_official_protected else 0.0,
        "is_risky_tld": 1.0 if tld in RISKY_TLDS else 0.0,
        "typosquat_hit": 1.0 if typosquat_match else 0.0,
        "credential_keyword_hits": float(cred_hits),
        "has_non_std_port": 1.0 if has_non_std_port else 0.0,
    }

    # Combine flag weights smoothly with saturation cap at 0.99
    raw_sum = sum(f.weight for f in flags)
    forensic_score = min(0.99, 1.0 - math.exp(-1.25 * raw_sum)) if raw_sum > 0 else 0.0

    return UrlForensicResult(
        raw_url=raw_url,
        normalized_url=normalized,
        scheme=scheme,
        host=host_lower,
        decoded_host=decoded_host,
        registrable_domain=registrable,
        subdomains=subdomains,
        tld=tld,
        is_ip_host=is_ip,
        is_shortener=is_shortener,
        has_punycode=has_punycode,
        homoglyph_hits=homoglyph_hits,
        ascii_skeleton_host=ascii_skeleton,
        typosquat_match=typosquat_match,
        flags=flags,
        features=features,
        forensic_score=forensic_score,
    )
