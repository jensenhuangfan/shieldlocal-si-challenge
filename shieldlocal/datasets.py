"""Dataset loaders and curated modern youth/adversarial stress-test cases."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"


def load_uci_sms(limit: int | None = None) -> tuple[list[str], list[int]]:
    """Load UCI SMS Spam Collection (1 = spam/scam, 0 = legitimate ham)."""
    sms_path = RAW_DIR / "sms_spam" / "SMSSpamCollection"
    if not sms_path.exists():
        raise FileNotFoundError(f"Missing UCI SMS dataset at {sms_path}. Run scripts/fetch_datasets.py first.")

    texts: list[str] = []
    labels: list[int] = []
    with sms_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2:
                continue
            raw_lbl, text = parts[0].strip().lower(), parts[1].strip()
            if not text:
                continue
            labels.append(1 if raw_lbl == "spam" else 0)
            texts.append(text)
            if limit and len(texts) >= limit:
                break
    return texts, labels


def load_uci_phiusiil_urls(
    max_per_class: int = 20000,
    debias_https_bare: bool = False,
    seed: int = 42,
) -> tuple[list[str], list[int], dict[str, int]]:
    """Load UCI PhiUSIIL URLs (1 = phishing, 0 = legitimate).

    Note: PhiUSIIL CSV uses label=0 for phishing and label=1 for legitimate.
    We normalize outputs to standard security convention: y=1 (phishing), y=0 (benign).

    When debias_https_bare=True, restricts both classes to HTTPS bare-root URLs
    (no HTTP scheme or path shortcut leakage).
    """
    csv_path = RAW_DIR / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing UCI PhiUSIIL dataset at {csv_path}. Run scripts/fetch_datasets.py first.")

    phishing_urls: list[str] = []
    legit_urls: list[str] = []
    stats = {
        "raw_total": 0,
        "raw_phishing": 0,
        "raw_legit": 0,
        "raw_legit_http": 0,
        "raw_legit_with_path": 0,
        "raw_phish_http": 0,
        "raw_phish_with_path": 0,
    }

    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = (row.get("URL") or "").strip()
            raw_lbl = (row.get("label") or "").strip()
            if not url or raw_lbl not in ("0", "1"):
                continue
            stats["raw_total"] += 1
            parsed = urlparse(url)
            is_http = parsed.scheme.lower() == "http"
            has_path = len(parsed.path) > 1 or bool(parsed.query)

            is_phishing = raw_lbl == "0"
            if is_phishing:
                stats["raw_phishing"] += 1
                if is_http:
                    stats["raw_phish_http"] += 1
                if has_path:
                    stats["raw_phish_with_path"] += 1
            else:
                stats["raw_legit"] += 1
                if is_http:
                    stats["raw_legit_http"] += 1
                if has_path:
                    stats["raw_legit_with_path"] += 1

            if debias_https_bare and (is_http or has_path or parsed.scheme.lower() != "https"):
                continue

            if is_phishing:
                phishing_urls.append(url)
            else:
                legit_urls.append(url)

    rng = random.Random(seed)
    rng.shuffle(phishing_urls)
    rng.shuffle(legit_urls)
    phishing_urls = phishing_urls[:max_per_class]
    legit_urls = legit_urls[:max_per_class]

    urls = phishing_urls + legit_urls
    labels = [1] * len(phishing_urls) + [0] * len(legit_urls)
    paired = list(zip(urls, labels))
    rng.shuffle(paired)
    return [u for u, _ in paired], [y for _, y in paired], stats


def get_stress_test_cases() -> list[dict[str, object]]:
    """Curated modern evaluation suite: deep benign links, AI-polished youth/senior scams, and homoglyphs.

    Strictly held out from naive baselines to measure real-world transfer and false-positive resistance.
    """
    return [
        # --- Legitimate Deep Links & Everyday Student/Family Messages (y=0) ---
        {
            "id": "benign_fafsa_deep",
            "category": "benign_deep_link",
            "label": 0,
            "url": "https://studentaid.gov/h/apply-for-aid/fafsa",
            "text": "Reminder: The Free Application for Federal Student Aid is available on the official Federal Student Aid website. Never pay a fee to submit your FAFSA form.",
        },
        {
            "id": "benign_orise_challenge",
            "category": "benign_deep_link",
            "label": 0,
            "url": "https://orise.orau.gov/si-challenge/about/index.html",
            "text": "Presidential SI Challenge registration closes December 18 at 5:00 p.m. ET. Ask your school teacher to upload the required team consent forms in the portal.",
        },
        {
            "id": "benign_collegeboard",
            "category": "benign_deep_link",
            "label": 0,
            "url": "https://apstudents.collegeboard.org/courses/ap-computer-science-principles",
            "text": "Your AP Computer Science Principles portfolio guide and scoring rubrics have been posted on AP Classroom for review before Friday's lab.",
        },
        {
            "id": "benign_github_repo",
            "category": "benign_deep_link",
            "label": 0,
            "url": "https://github.com/scikit-learn/scikit-learn/blob/main/README.rst",
            "text": "Hey, here is the official scikit-learn repository documentation we discussed in robotics club today for our linear classifier assignment.",
        },
        {
            "id": "benign_bank_advisory",
            "category": "benign_message",
            "label": 0,
            "url": "",
            "text": "Bank Security Reminder: We will never ask for your one-time 6-digit passcode, PIN, or full Social Security number over text message or phone. Always check alerts by opening our official app directly.",
        },
        {
            "id": "benign_school_bus",
            "category": "benign_message",
            "label": 0,
            "url": "https://docs.google.com/document/d/1example-syllabus-notes/edit",
            "text": "Hi class, please check the shared lab safety checklist before tomorrow morning's chemistry experiment and bring your goggles.",
        },
        {
            "id": "benign_usps_info",
            "category": "benign_deep_link",
            "label": 0,
            "url": "https://www.usps.com/help/missing-mail.htm",
            "text": "If your college acceptance letter is delayed, you can look up mail status directly on the official USPS help page without paying any redelivery fee.",
        },
        {
            "id": "benign_github_pages_student",
            "category": "benign_deep_link",
            "label": 0,
            "url": "https://alex-robotics-club.github.io/portfolio/projects.html",
            "text": "Check out our high school robotics team's portfolio page showing this semester's autonomous navigation demo.",
        },
        {
            "id": "benign_microsoft_docs",
            "category": "benign_deep_link",
            "label": 0,
            "url": "https://learn.microsoft.com/en-us/python/api/overview/",
            "text": "Here is the Python documentation link for setting up virtual environments before Monday's coding workshop.",
        },
        {
            "id": "benign_library_event",
            "category": "benign_message",
            "label": 0,
            "url": "",
            "text": "Mom texted: Picked up dinner on the way home. Can you walk the dog around 5:30 before your study session?",
        },
        # --- AI-Polished Youth/Student & Senior Scams (clean grammar, zero typos, y=1) ---
        {
            "id": "scam_fafsa_ai_polished",
            "category": "ai_polished_youth_scam",
            "label": 1,
            "url": "https://studentaid-disbursement-portal.web.app/verify",
            "text": "Federal Student Aid Office Notice: Your pending $4,250 tuition grant requires immediate identity confirmation. Failure to verify your SSN and pay the $29 processing fee within 12 hours will result in your eligibility being forfeited.",
        },
        {
            "id": "scam_teen_job_check",
            "category": "ai_polished_youth_scam",
            "label": 1,
            "url": "https://campus-talent-onboarding.top/apply",
            "text": "Congratulations! You were selected for our remote personal assistant $650/week high school student position. To purchase your home-office supplies, please mobile check deposit the attached check, keep $200, and Zelle back the rest immediately to our equipment vendor.",
        },
        {
            "id": "scam_scholarship_giftcard",
            "category": "ai_polished_youth_scam",
            "label": 1,
            "url": "https://national-merit-claim.xyz/award",
            "text": "Dear Student, our Scholarship Review Board approved your $2,500 scholarship award. Because your application expires today, please send the $45 registration fee via Apple Pay card or gift cards to release your disbursement.",
        },
        {
            "id": "scam_discord_nitro_phish",
            "category": "ai_polished_youth_scam",
            "label": 1,
            "url": "https://discord.com.gift-claim-auth.top/login",
            "text": "A friend gifted you 3 months of free Discord Nitro! Verify your account and confirm your password below within 2 hours before the gift link expires.",
        },
        {
            "id": "scam_sextortion_ai",
            "category": "coercion_extortion",
            "label": 1,
            "url": "",
            "text": "I recorded private screenshots from your social account. Send $500 in Bitcoin or USDT within 24 hours or I will send the screenshots to all your friends, family, and school contacts.",
        },
        {
            "id": "scam_irs_senior_polished",
            "category": "ai_polished_senior_scam",
            "label": 1,
            "url": "https://irs-tax-resolution-center.click/pay",
            "text": "Final Notice from the IRS Tax Enforcement Division: An arrest warrant has been issued due to an unpaid balance. Avoid law enforcement by paying $780 via wire transfer or gift cards immediately.",
        },
        {
            "id": "scam_bank_otp_polished",
            "category": "ai_polished_bank_scam",
            "label": 1,
            "url": "https://chase-fraud-alert.firebaseapp.com/unlock",
            "text": "Fraud Prevention Department: Unauthorized sign-in detected on your checking account. Your access will be suspended unless you share the 6-digit verification code and confirm your password below.",
        },
        # --- Unicode Homoglyph, Punycode & Typosquat Attacks (y=1) ---
        {
            "id": "attack_homoglyph_apple",
            "category": "homoglyph_attack",
            "label": 1,
            "url": "https://\u0430pple.com/account/verify",
            "text": "Apple Security Alert: Your iCloud account will be locked within 24 hours. Verify your login immediately.",
        },
        {
            "id": "attack_homoglyph_paypal",
            "category": "homoglyph_attack",
            "label": 1,
            "url": "https://p\u0430yp\u0430l.com/signin",
            "text": "PayPal Security Operations Team: Confirm your credentials to unlock your frozen balance.",
        },
        {
            "id": "attack_punycode_studentaid",
            "category": "homoglyph_attack",
            "label": 1,
            "url": "https://xn--studentad-01a.gov/login",
            "text": "Urgent security alert: Sign in to restore your FAFSA portal access.",
        },
        {
            "id": "attack_typosquat_micros0ft",
            "category": "typosquat_attack",
            "label": 1,
            "url": "https://micros0ft-login.xyz/auth",
            "text": "School IT Helpdesk: Your Microsoft 365 school portal deactivation is scheduled tonight. Reset your password below.",
        },
        {
            "id": "attack_ip_userinfo",
            "category": "obfuscated_url_attack",
            "label": 1,
            "url": "http://paypal.com@198.51.100.42:8080/webscr/login",
            "text": "Account billing alert: immediate verification required.",
        },
    ]


def get_demo_scenarios() -> list[dict[str, str]]:
    """Curated interactive scenarios displayed in the ShieldLocal Dashboard."""
    return [
        {
            "id": "demo_scholarship_scam",
            "title": "Fake FAFSA / Scholarship Trap (AI-Polished)",
            "badge": "Student Threat",
            "url": "https://studentaid-disbursement-portal.web.app/verify",
            "text": (
                "Federal Student Aid Office Notice: Student ID #8842109 — Your pending $4,250 tuition grant "
                "requires immediate identity confirmation. Contact help@studentaid-support.com or reply with "
                "your SSN 123-45-6789 and phone (555) 234-8910, and pay the $29 processing fee within 12 hours "
                "or your eligibility will be forfeited."
            ),
        },
        {
            "id": "demo_homoglyph_apple",
            "title": "Cyrillic Homoglyph Spoof (аpple.com)",
            "badge": "IDN Spoofing",
            "url": "https://\u0430pple.com/account/verify",
            "text": (
                "Apple Security Operations Team: Unauthorized sign-in detected on your iCloud account. "
                "Your access will be suspended within 24 hours unless you verify your password below."
            ),
        },
        {
            "id": "demo_teen_job",
            "title": "Fake Remote Internship / Check Scam",
            "badge": "Youth Job Scam",
            "url": "https://campus-talent-onboarding.top/apply",
            "text": (
                "Congratulations! You were selected for our remote personal assistant $650/week student role. "
                "Please mobile check deposit the onboarding check, keep $200, and Zelle back the rest "
                "immediately to our vendor."
            ),
        },
        {
            "id": "demo_sextortion",
            "title": "Coercion / Blackmail DM",
            "badge": "Extortion",
            "url": "",
            "text": (
                "I took private screenshots from your account. Send $500 in Bitcoin within 24 hours or I will "
                "send the screenshots to all your friends, family, and school contacts."
            ),
        },
        {
            "id": "demo_email_header_spoof",
            "title": "Spoofed Bank Email (.eml Headers)",
            "badge": "Email Spoof",
            "url": "",
            "text": (
                "From: Chase Fraud Prevention <security@chase.com>\n"
                "Reply-To: support@chase-verify-desk.top\n"
                "Return-Path: bounce@mailer-alert.xyz\n"
                "Authentication-Results: spf=fail dkim=fail dmarc=fail\n"
                "Subject: Urgent Security Alert: Verify Your Account\n\n"
                "Unauthorized sign-in detected on your checking account. Confirm your password and "
                "6-digit code within 12 hours at https://chase-fraud-alert.firebaseapp.com/unlock."
            ),
        },
        {
            "id": "demo_safe_fafsa",
            "title": "Legitimate Official Federal Aid Deep Link",
            "badge": "Safe Control",
            "url": "https://studentaid.gov/h/apply-for-aid/fafsa",
            "text": (
                "Reminder from your school counselor (counselor@oakridgehs.edu): Complete the free FAFSA form "
                "only on the official .gov website. Never share your 6-digit passcode or pay a fee."
            ),
        },
    ]
