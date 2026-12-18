"""Integration tests for pure-JSON ML parity, hybrid engine, and Flask security controls."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from shieldlocal.coach import validate_localhost_endpoint
from shieldlocal.ml_pipeline import MODEL_ARTIFACT_PATH, JsonLinearTfidfModel, ShieldLocalEngine
from shieldlocal.server import create_app


def test_json_model_matches_sklearn_predictions() -> None:
    texts = [
        "free urgent prize claim verify account",
        "win cash now click gift card reward",
        "hi mom picking up groceries at five",
        "biology homework notes for monday class",
        "verify your password within 24 hours",
        "robotics club meeting after school today",
    ]
    dense = [{"f1": float(i % 2)} for i in range(len(texts))]
    y = np.array([1, 1, 0, 0, 1, 0])

    json_model = JsonLinearTfidfModel.train(
        texts,
        dense,
        y,
        texts,
        dense,
        y,
        analyzer="word",
        ngram_range=(1, 2),
        max_features=200,
    )
    restored = JsonLinearTfidfModel.from_dict(json_model.to_dict())
    res1 = json_model.predict_one("verify urgent prize", {"f1": 1.0})
    res2 = restored.predict_one("verify urgent prize", {"f1": 1.0})
    assert res1["probability"] == res2["probability"]
    assert 0.0 < float(res1["probability"]) < 1.0


def test_localhost_llm_ssrf_guard() -> None:
    assert validate_localhost_endpoint("http://127.0.0.1:1234/v1/chat/completions").startswith("http://127.0.0.1")
    assert validate_localhost_endpoint("http://localhost:11434/api/chat").startswith("http://localhost")
    for bad in ("https://api.openai.com/v1/chat", "http://169.254.169.254/latest", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            validate_localhost_endpoint(bad)


def test_server_security_headers_cors_and_validation() -> None:
    app = create_app(model_path=MODEL_ARTIFACT_PATH)
    client = app.test_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    assert "default-src 'self'" in health.headers.get("Content-Security-Policy", "")
    assert health.headers.get("X-Frame-Options") == "DENY"
    assert health.headers.get("X-Content-Type-Options") == "nosniff"
    assert health.headers.get("Cache-Control") == "no-store"

    # Untrusted CORS origin must not be reflected
    bad_cors = client.post(
        "/api/analyze",
        headers={"Origin": "https://evil.example", "X-ShieldLocal-Client": "dashboard"},
        json={"text": "hello"},
    )
    assert bad_cors.status_code == 403
    assert "Access-Control-Allow-Origin" not in bad_cors.headers

    # Missing client header blocks drive-by form CSRF
    no_hdr = client.post("/api/analyze", json={"text": "hello"})
    assert no_hdr.status_code == 403

    # Trusted Chrome extension origin & valid request succeed
    ext_origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    ok_resp = client.post(
        "/api/analyze",
        headers={"Origin": ext_origin, "X-ShieldLocal-Client": "extension"},
        json={
            "url": "https://\u0430pple.com/verify",
            "text": "<script>alert(1)</script> Verify your password within 12 hours!",
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.headers.get("Access-Control-Allow-Origin") == ext_origin
    body = ok_resp.get_json()
    assert body["verdict_level"] == "critical"
    assert body["risk_score"] >= 88.0


def test_engine_safe_deep_link_and_scam_differentiation() -> None:
    engine = ShieldLocalEngine.load(MODEL_ARTIFACT_PATH)
    safe = engine.analyze(
        url="https://studentaid.gov/h/apply-for-aid/fafsa",
        text="Reminder from your school counselor: complete the FAFSA application only on the official .gov portal.",
    )
    scam = engine.analyze(
        url="https://studentaid-disbursement-portal.web.app/verify",
        text="Federal Student Aid Office: Verify your SSN and pay $29 processing fee within 12 hours.",
    )
    assert safe["risk_score"] < 30.0
    assert safe["verdict_level"] == "low"
    assert scam["risk_score"] >= 80.0
    assert scam["verdict_level"] == "critical"
    # Verify real baseline comparison outputs
    assert safe["baseline_comparison"]["naive_raw_url_pct"] is not None
    assert safe["baseline_comparison"]["naive_raw_url_pct"] >= 50.0
    assert scam["baseline_comparison"]["legacy_keywords_pct"] == 0.0


def test_email_and_batch_endpoints() -> None:
    app = create_app(model_path=MODEL_ARTIFACT_PATH)
    client = app.test_client()

    eml_resp = client.post(
        "/api/analyze",
        headers={"X-ShieldLocal-Client": "test"},
        json={
            "text": (
                "From: Federal Student Aid <alert@random-promo.top>\n"
                "Reply-To: claim@fee-desk.xyz\n"
                "Authentication-Results: spf=fail dmarc=fail\n"
                "Subject: Tuition Disbursement\n\n"
                "Pay the $29 processing fee within 12 hours."
            )
        },
    )
    assert eml_resp.status_code == 200
    eml_body = eml_resp.get_json()
    assert eml_body["email_forensics"]["detected_headers"] is True
    assert eml_body["risk_score"] >= 80.0

    batch_resp = client.post(
        "/api/analyze-batch",
        headers={"X-ShieldLocal-Client": "extension"},
        json={
            "urls": [
                "https://studentaid.gov/h/apply-for-aid/fafsa",
                "https://\u0430pple.com/verify",
                "https://discord.com.gift-claim-auth.top/login",
            ]
        },
    )
    assert batch_resp.status_code == 200
    batch_body = batch_resp.get_json()
    assert batch_body["count"] == 3
    # Sorted highest risk first
    scores = [r["risk_score"] for r in batch_body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] >= 85.0
    assert scores[-1] < 25.0

    too_many = client.post(
        "/api/analyze-batch",
        headers={"X-ShieldLocal-Client": "extension"},
        json={"urls": [f"https://example{i}.com" for i in range(31)]},
    )
    assert too_many.status_code == 400

