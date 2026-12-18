"""Secure local Flask web server for ShieldLocal.

Binds strictly to 127.0.0.1, enforces strict CSP/anti-clickjacking/no-store headers,
validates inputs with Pydantic, masks PII before any logging, and restricts CORS
to localhost and verified Chrome Extension origins.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory
from pydantic import BaseModel, Field, ValidationError

from shieldlocal.coach import build_playbook, optional_local_llm_explain, validate_localhost_endpoint
from shieldlocal.datasets import get_demo_scenarios
from shieldlocal.ml_pipeline import ARTIFACTS_DIR, MODEL_ARTIFACT_PATH, ShieldLocalEngine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
BENCHMARKS_PATH = ARTIFACTS_DIR / "benchmarks.json"

_ALLOWED_ORIGINS = frozenset(
    {
        "http://127.0.0.1:8765",
        "http://localhost:8765",
    }
)
_CHROME_EXT_ORIGIN_RE = re.compile(r"^chrome-extension://[a-p]{32}$")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("shieldlocal")


class AnalyzeRequest(BaseModel):
    text: str = Field(default="", max_length=16000)
    url: str = Field(default="", max_length=2048)
    raw_email: str = Field(default="", max_length=16000)
    use_local_llm: bool = Field(default=False)
    local_llm_endpoint: str = Field(default="http://127.0.0.1:1234/v1/chat/completions", max_length=256)
    local_llm_model: str = Field(default="local-model", max_length=120)


class AnalyzeBatchRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=30)


class _RateLimiter:
    """Simple sliding-window rate limiter per client address."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        bucket = self._hits[key]
        cutoff = now - self.window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True


def _is_trusted_origin(origin: str | None) -> bool:
    if not origin:
        return False
    if origin in _ALLOWED_ORIGINS:
        return True
    return bool(_CHROME_EXT_ORIGIN_RE.fullmatch(origin))


def create_app(model_path: Path = MODEL_ARTIFACT_PATH, benchmarks_path: Path = BENCHMARKS_PATH) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    engine = ShieldLocalEngine.load(model_path)
    limiter = _RateLimiter(max_requests=90, window_seconds=60)

    # TODO(security): Single-user local analyzer intentionally has no login accounts;
    # access is restricted to 127.0.0.1 with strict Origin + custom client header checks
    # to block cross-site requests from untrusted browser tabs.

    @app.before_request
    def _guard_requests() -> Response | None:
        if request.method not in ("GET", "POST", "OPTIONS"):
            return jsonify({"error": "Method not allowed"}), 405

        client_ip = request.remote_addr or "127.0.0.1"
        if not limiter.allow(client_ip):
            return jsonify({"error": "Rate limit exceeded. Please wait briefly and try again."}), 429

        if request.method == "POST":
            origin = request.headers.get("Origin")
            if origin and not _is_trusted_origin(origin):
                return jsonify({"error": "Untrusted request origin"}), 403
            client_hdr = request.headers.get("X-ShieldLocal-Client", "")
            if client_hdr not in ("dashboard", "extension", "test"):
                return jsonify({"error": "Missing or invalid client header"}), 403
        return None

    @app.after_request
    def _apply_security_headers(resp: Response) -> Response:
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "object-src 'none'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'"
        )
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

        origin = request.headers.get("Origin")
        if _is_trusted_origin(origin):
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-ShieldLocal-Client"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Vary"] = "Origin"
        return resp

    @app.route("/", methods=["GET"])
    def index() -> Response:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.route("/favicon.ico", methods=["GET"])
    def favicon() -> Response:
        return send_from_directory(STATIC_DIR, "favicon.png", mimetype="image/png")

    @app.route("/api/health", methods=["GET"])
    def health() -> Response:
        return jsonify(
            {
                "status": "ok",
                "model_loaded": bool(engine.url_model and engine.text_model),
                "metadata": engine.metadata,
                "zero_cloud_calls": True,
            }
        )

    @app.route("/api/samples", methods=["GET"])
    def samples() -> Response:
        return jsonify({"scenarios": get_demo_scenarios()})

    @app.route("/api/benchmarks", methods=["GET"])
    def benchmarks() -> Response:
        if not benchmarks_path.exists():
            return jsonify({"available": False, "error": "Benchmarks not generated yet."}), 404
        data = json.loads(benchmarks_path.read_text(encoding="utf-8"))
        return jsonify({"available": True, **data})

    @app.route("/api/analyze", methods=["POST", "OPTIONS"])
    def analyze() -> Response:
        if request.method == "OPTIONS":
            return Response(status=204)

        raw_json = request.get_json(silent=True)
        if not isinstance(raw_json, dict):
            return jsonify({"error": "Invalid JSON request body"}), 400

        try:
            payload = AnalyzeRequest.model_validate(raw_json)
        except ValidationError:
            return jsonify({"error": "Input failed validation or exceeded maximum length."}), 400

        if not payload.text.strip() and not payload.url.strip() and not payload.raw_email.strip():
            return jsonify({"error": "Provide a suspicious message, URL, or .eml email to inspect."}), 400

        try:
            t0 = time.perf_counter()
            result = engine.analyze(text=payload.text, url=payload.url, raw_email=payload.raw_email)
            result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            result["playbook"] = build_playbook(result)
            if payload.use_local_llm:
                try:
                    endpoint = validate_localhost_endpoint(payload.local_llm_endpoint)
                    result["local_llm"] = optional_local_llm_explain(
                        result, endpoint=endpoint, model_name=payload.local_llm_model
                    )
                except ValueError:
                    result["local_llm"] = {
                        "used_local_llm": False,
                        "explanation": "Blocked non-localhost LLM endpoint to enforce zero-cloud privacy.",
                    }
            # Log only aggregate verdict & redacted count—never raw user text or PII
            logger.info(
                "Analyzed item verdict=%s score=%s urls=%d pii_masked=%d",
                result["verdict"],
                result["risk_score"],
                len(result["urls"]),
                result["pii_redaction"]["total_redacted"],
            )
            return jsonify(result)
        except Exception:
            logger.exception("Unexpected error during analysis")
            return jsonify({"error": "Internal analysis error"}), 500

    @app.route("/api/analyze-batch", methods=["POST", "OPTIONS"])
    def analyze_batch() -> Response:
        if request.method == "OPTIONS":
            return Response(status=204)

        raw_json = request.get_json(silent=True)
        if not isinstance(raw_json, dict):
            return jsonify({"error": "Invalid JSON request body"}), 400

        try:
            payload = AnalyzeBatchRequest.model_validate(raw_json)
        except ValidationError:
            return jsonify({"error": "Batch URL list failed validation (max 30 URLs)."}), 400

        cleaned_urls = [str(u).strip()[:2048] for u in payload.urls if isinstance(u, str) and str(u).strip()]
        if not cleaned_urls:
            return jsonify({"error": "No valid URLs provided."}), 400

        try:
            t0 = time.perf_counter()
            results = engine.analyze_urls_batch(cleaned_urls)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.info("Batch analyzed %d unique URLs in %.2f ms", len(results), elapsed_ms)
            return jsonify({"count": len(results), "elapsed_ms": elapsed_ms, "results": results})
        except Exception:
            logger.exception("Unexpected error during batch analysis")
            return jsonify({"error": "Internal batch analysis error"}), 500

    return app


def main() -> None:
    app = create_app()
    # Strictly bind to loopback 127.0.0.1 (never 0.0.0.0)
    app.run(host="127.0.0.1", port=8765, debug=False)


if __name__ == "__main__":
    main()
