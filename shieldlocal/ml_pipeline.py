"""Multi-modal on-device ML + forensic hybrid engine for ShieldLocal.

Design choices:
- Zero pickle/joblib serialization: models export pure JSON vocabularies, weights,
  and scaling constants so artifacts are inspectable and free of deserialization risks.
- De-biased URL representation: removes http:// vs https:// shortcut leakage by modeling
  normalized domain/path character n-grams alongside static forensic features.
- Dual-channel calibrated fusion + deterministic homoglyph/impersonation guardrails.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from shieldlocal.coercion_taxonomy import analyze_coercion
from shieldlocal.email_forensics import looks_like_raw_email, parse_and_inspect_email
from shieldlocal.pii import redact_pii
from shieldlocal.url_forensics import UrlForensicResult, analyze_url, defang_url, extract_urls

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "shieldlocal_model.json"

_URL_STRIP_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)

LEGACY_KEYWORDS: tuple[str, ...] = (
    "free",
    "win",
    "winner",
    "prize",
    "claim",
    "txt",
    "text",
    "call now",
    "urgent",
    "cash",
    "£",
    "click here",
    "ringtone",
    "nokia",
    "unsubscribe",
)


def keyword_baseline_score(text: str) -> float:
    """Legacy keyword-matching baseline (0.0 to 0.95) for live comparison & ablation."""
    if not text:
        return 0.0
    low = text.lower()
    hits = sum(1 for kw in LEGACY_KEYWORDS if kw in low)
    return min(0.95, hits * 0.28)


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _logit(p: float) -> float:
    clipped = min(max(p, 1e-5), 1.0 - 1e-5)
    return math.log(clipped / (1.0 - clipped))


def normalize_url_for_ml(raw_url: str) -> str:
    """Strip scheme and www. prefix so URL ML does not cheat on dataset formatting shortcuts."""
    info = analyze_url(raw_url)
    cleaned = info.normalized_url
    if "://" in cleaned:
        cleaned = cleaned.split("://", 1)[1]
    host = info.decoded_host.removeprefix("www.")
    if cleaned.lower().startswith("www."):
        cleaned = cleaned[4:]
    return f"{host} {cleaned}".lower()


def clean_text_for_ml(text: str) -> str:
    """Redact PII and strip raw URLs so text ML learns linguistic patterns independently."""
    masked = redact_pii(text, preserve_urls=False).masked_text
    return _URL_STRIP_RE.sub(" __URL__ ", masked).strip()


def _fit_temperature_calibration(logits: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Fit Platt/temperature calibration parameters (a, b) on held-out validation logits."""
    if len(np.unique(y_val)) < 2:
        return 1.0, 0.0
    cal = LogisticRegression(C=1.0, max_iter=500)
    cal.fit(logits.reshape(-1, 1), y_val)
    return float(cal.coef_[0][0]), float(cal.intercept_[0])


@dataclass
class JsonLinearTfidfModel:
    """Pure-JSON linear + dense-feature classifier with calibrated probabilities."""

    analyzer: str
    ngram_range: tuple[int, int]
    lowercase: bool
    vocab: dict[str, int]
    idf: list[float]
    dense_feature_names: list[str]
    scaler_mean: list[float]
    scaler_scale: list[float]
    tfidf_weights: list[float]
    dense_weights: list[float]
    intercept: float
    cal_a: float
    cal_b: float

    def __post_init__(self) -> None:
        self._inv_vocab: dict[int, str] = {idx: term for term, idx in self.vocab.items()}

    @classmethod
    def train(
        cls,
        texts: list[str],
        dense_dicts: list[dict[str, float]],
        y: np.ndarray,
        val_texts: list[str],
        val_dense_dicts: list[dict[str, float]],
        val_y: np.ndarray,
        *,
        analyzer: str,
        ngram_range: tuple[int, int],
        max_features: int,
        c_reg: float = 2.0,
    ) -> "JsonLinearTfidfModel":
        vec = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
            lowercase=True,
        )
        x_tfidf = vec.fit_transform(texts)
        dense_names = sorted(dense_dicts[0].keys()) if dense_dicts else []
        x_dense = np.array([[d.get(k, 0.0) for k in dense_names] for d in dense_dicts], dtype=np.float64)

        scaler = StandardScaler()
        if len(dense_names):
            scaler.fit(x_dense)
            # Floor scale at 0.25 so rare binary features do not explode during inference
            scaler.scale_ = np.maximum(scaler.scale_, 0.25)
            x_dense_scaled = np.clip((x_dense - scaler.mean_) / scaler.scale_, -4.0, 4.0)
        else:
            x_dense_scaled = np.zeros((len(texts), 0))

        from scipy.sparse import csr_matrix, hstack

        x_full = hstack([x_tfidf, csr_matrix(x_dense_scaled)], format="csr")
        clf = LogisticRegression(C=c_reg, max_iter=1000, class_weight="balanced")
        clf.fit(x_full, y)

        # Calibrate on validation split
        x_val_tfidf = vec.transform(val_texts)
        x_val_dense = np.array([[d.get(k, 0.0) for k in dense_names] for d in val_dense_dicts], dtype=np.float64)
        x_val_dense_scaled = (
            np.clip((x_val_dense - scaler.mean_) / scaler.scale_, -4.0, 4.0)
            if len(dense_names)
            else np.zeros((len(val_texts), 0))
        )
        x_val_full = hstack([x_val_tfidf, csr_matrix(x_val_dense_scaled)], format="csr")
        val_logits = clf.decision_function(x_val_full)
        cal_a, cal_b = _fit_temperature_calibration(val_logits, val_y)

        n_tfidf = len(vec.vocabulary_)
        ordered_vocab = {term: int(idx) for term, idx in sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])}
        coef = clf.coef_[0]

        return cls(
            analyzer=analyzer,
            ngram_range=ngram_range,
            lowercase=True,
            vocab=ordered_vocab,
            idf=[float(v) for v in vec.idf_],
            dense_feature_names=dense_names,
            scaler_mean=[float(v) for v in (scaler.mean_ if len(dense_names) else [])],
            scaler_scale=[float(max(v, 0.25)) for v in (scaler.scale_ if len(dense_names) else [])],
            tfidf_weights=[float(v) for v in coef[:n_tfidf]],
            dense_weights=[float(v) for v in coef[n_tfidf:]],
            intercept=float(clf.intercept_[0]),
            cal_a=cal_a,
            cal_b=cal_b,
        )

    def _extract_ngrams(self, text: str) -> Iterable[str]:
        s = text.lower() if self.lowercase else text
        min_n, max_n = self.ngram_range
        if self.analyzer == "char":
            for n in range(min_n, max_n + 1):
                if len(s) >= n:
                    for i in range(len(s) - n + 1):
                        yield s[i : i + n]
        elif self.analyzer == "char_wb":
            for token in re.findall(r"\S+", s):
                padded = f" {token} "
                for n in range(min_n, max_n + 1):
                    if len(padded) >= n:
                        for i in range(len(padded) - n + 1):
                            yield padded[i : i + n]
        else:
            words = re.findall(r"(?u)\b\w\w+\b", s)
            for n in range(min_n, max_n + 1):
                if len(words) >= n:
                    for i in range(len(words) - n + 1):
                        yield " ".join(words[i : i + n])

    def predict_one(self, text: str, dense_dict: dict[str, float]) -> dict[str, object]:
        counts = Counter(term for term in self._extract_ngrams(text) if term in self.vocab)
        tfidf_vec: dict[int, float] = {}
        norm_sq = 0.0
        for term, tf in counts.items():
            idx = self.vocab[term]
            val = (1.0 + math.log(tf)) * self.idf[idx]
            tfidf_vec[idx] = val
            norm_sq += val * val

        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        raw_logit = self.intercept
        token_contribs: list[tuple[str, float]] = []

        inv_vocab = self._inv_vocab
        for idx, val in tfidf_vec.items():
            scaled_val = val / norm
            contrib = scaled_val * self.tfidf_weights[idx]
            raw_logit += contrib
            if abs(contrib) > 0.02:
                token_contribs.append((inv_vocab[idx], contrib))

        dense_contribs: list[tuple[str, float]] = []
        for i, name in enumerate(self.dense_feature_names):
            raw_val = dense_dict.get(name, 0.0)
            z_val = max(-4.0, min(4.0, (raw_val - self.scaler_mean[i]) / self.scaler_scale[i]))
            contrib = z_val * self.dense_weights[i]
            raw_logit += contrib
            if abs(contrib) > 0.04:
                dense_contribs.append((name, contrib))

        calibrated_logit = self.cal_a * raw_logit + self.cal_b
        prob = _sigmoid(calibrated_logit)

        top_risk_tokens = [
            {"token": tok, "impact": round(val, 3)}
            for tok, val in sorted(token_contribs, key=lambda x: x[1], reverse=True)[:5]
            if val > 0
        ]
        top_dense = [
            {"feature": feat, "impact": round(val, 3)}
            for feat, val in sorted(dense_contribs, key=lambda x: x[1], reverse=True)[:4]
            if val > 0
        ]
        return {
            "probability": round(prob, 4),
            "raw_logit": round(raw_logit, 4),
            "top_tokens": top_risk_tokens,
            "top_features": top_dense,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "analyzer": self.analyzer,
            "ngram_range": list(self.ngram_range),
            "lowercase": self.lowercase,
            "vocab": self.vocab,
            "idf": self.idf,
            "dense_feature_names": self.dense_feature_names,
            "scaler_mean": self.scaler_mean,
            "scaler_scale": self.scaler_scale,
            "tfidf_weights": self.tfidf_weights,
            "dense_weights": self.dense_weights,
            "intercept": self.intercept,
            "cal_a": self.cal_a,
            "cal_b": self.cal_b,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "JsonLinearTfidfModel":
        return cls(
            analyzer=str(data["analyzer"]),
            ngram_range=(int(data["ngram_range"][0]), int(data["ngram_range"][1])),
            lowercase=bool(data["lowercase"]),
            vocab={str(k): int(v) for k, v in data["vocab"].items()},
            idf=[float(x) for x in data["idf"]],
            dense_feature_names=[str(x) for x in data["dense_feature_names"]],
            scaler_mean=[float(x) for x in data["scaler_mean"]],
            scaler_scale=[float(x) for x in data["scaler_scale"]],
            tfidf_weights=[float(x) for x in data["tfidf_weights"]],
            dense_weights=[float(x) for x in data["dense_weights"]],
            intercept=float(data["intercept"]),
            cal_a=float(data["cal_a"]),
            cal_b=float(data["cal_b"]),
        )


class ShieldLocalEngine:
    """Unified hybrid on-device phishing & scam engine combining ML, forensics, and coercion."""

    def __init__(
        self,
        url_model: JsonLinearTfidfModel | None = None,
        text_model: JsonLinearTfidfModel | None = None,
        metadata: dict[str, object] | None = None,
        naive_url_model: JsonLinearTfidfModel | None = None,
    ) -> None:
        self.url_model = url_model
        self.text_model = text_model
        self.naive_url_model = naive_url_model
        self.metadata = metadata or {}

    def save(self, path: Path = MODEL_ARTIFACT_PATH) -> None:
        if not self.url_model or not self.text_model:
            raise ValueError("Cannot save incomplete ShieldLocalEngine.")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.1.0",
            "metadata": self.metadata,
            "url_model": self.url_model.to_dict(),
            "text_model": self.text_model.to_dict(),
        }
        if self.naive_url_model is not None:
            payload["naive_url_model"] = self.naive_url_model.to_dict()
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_ARTIFACT_PATH) -> "ShieldLocalEngine":
        if not path.exists():
            return cls(None, None, {"loaded": False})
        data = json.loads(path.read_text(encoding="utf-8"))
        naive_raw = data.get("naive_url_model")
        return cls(
            url_model=JsonLinearTfidfModel.from_dict(data["url_model"]),
            text_model=JsonLinearTfidfModel.from_dict(data["text_model"]),
            naive_url_model=JsonLinearTfidfModel.from_dict(naive_raw) if naive_raw else None,
            metadata={**data.get("metadata", {}), "loaded": True},
        )

    def _score_single_url(self, u: str) -> tuple[dict[str, object], float, float, float, bool]:
        forensic: UrlForensicResult = analyze_url(u)
        url_ml_res = (
            self.url_model.predict_one(normalize_url_for_ml(u), forensic.features)
            if self.url_model
            else {"probability": forensic.forensic_score, "top_tokens": [], "top_features": []}
        )
        p_ml = float(url_ml_res["probability"])
        f_score = float(forensic.forensic_score)

        combined_u = 0.55 * p_ml + 0.45 * f_score
        if forensic.features.get("is_official_protected", 0.0) == 1.0 and f_score < 0.25:
            combined_u = min(combined_u, 0.18)

        is_critical_spoof = False
        if forensic.homoglyph_hits or (
            forensic.typosquat_match
            and str(forensic.typosquat_match.get("kind"))
            in ("unicode_homoglyph", "unicode_homoglyph_typosquat", "brand_in_subdomain")
        ):
            combined_u = max(combined_u, 0.91)
            is_critical_spoof = True
        elif forensic.typosquat_match:
            combined_u = max(combined_u, 0.82)
            is_critical_spoof = True
        elif forensic.is_ip_host and f_score >= 0.4:
            combined_u = max(combined_u, 0.78)

        entry = {
            **forensic.to_dict(),
            "url_ml_probability": round(p_ml, 4),
            "url_combined_risk": round(combined_u, 4),
            "top_tokens": url_ml_res["top_tokens"],
            "top_features": url_ml_res["top_features"],
        }
        return entry, p_ml, f_score, combined_u, is_critical_spoof

    def analyze_urls_batch(self, urls: list[str]) -> list[dict[str, object]]:
        """Score up to 30 unique URLs on-device and return sorted highest-risk first."""
        seen: set[str] = set()
        results: list[dict[str, object]] = []
        for raw_u in urls:
            u = (raw_u or "").strip()
            if not u or u in seen:
                continue
            seen.add(u)
            entry, _, _, combined_u, _ = self._score_single_url(u)
            pct = round(min(99.0, combined_u * 100.0), 1)
            level = "critical" if pct >= 80 else ("high" if pct >= 55 else ("medium" if pct >= 28 else "low"))
            results.append(
                {
                    "raw_url": u,
                    "defanged_url": defang_url(u),
                    "decoded_host": entry["decoded_host"],
                    "risk_score": pct,
                    "verdict_level": level,
                    "flags": entry["flags"],
                }
            )
            if len(results) >= 30:
                break
        results.sort(key=lambda r: float(r["risk_score"]), reverse=True)
        return results

    def analyze(self, text: str = "", url: str = "", raw_email: str = "") -> dict[str, object]:
        """Run privacy-preserving local inference over message text, explicit URL, and/or .eml email."""
        raw_text = (text or "").strip()
        explicit_url = (url or "").strip()
        email_source = (raw_email or "").strip()
        if not email_source and looks_like_raw_email(raw_text):
            email_source = raw_text

        email_res = parse_and_inspect_email(email_source)
        text_for_analysis = (
            f"{email_res['subject']}\n{email_res['body_text']}".strip()
            if email_res["detected_headers"] and (raw_email or looks_like_raw_email(raw_text))
            else raw_text
        )

        pii = redact_pii(text_for_analysis, preserve_urls=True)
        candidate_urls: list[str] = []
        if explicit_url:
            candidate_urls.append(explicit_url)
        for extracted in extract_urls(text_for_analysis) + list(email_res.get("extracted_urls", [])):
            if extracted not in candidate_urls:
                candidate_urls.append(extracted)
        candidate_urls = candidate_urls[:5]  # Bound URLs analyzed per request

        url_analyses: list[dict[str, object]] = []
        max_url_combined = 0.0
        max_url_ml = 0.0
        max_url_forensic = 0.0
        has_critical_spoof = False

        for u in candidate_urls:
            entry, p_ml, f_score, combined_u, is_crit = self._score_single_url(u)
            max_url_ml = max(max_url_ml, p_ml)
            max_url_forensic = max(max_url_forensic, f_score)
            max_url_combined = max(max_url_combined, combined_u)
            has_critical_spoof = has_critical_spoof or is_crit
            url_analyses.append(entry)

        coercion_res = analyze_coercion(pii.masked_text)
        coercion_score = float(coercion_res["coercion_score"])
        if text_for_analysis:
            cleaned_text = clean_text_for_ml(text_for_analysis)
            text_ml_res = (
                self.text_model.predict_one(cleaned_text, coercion_res["features"])
                if self.text_model
                else {"probability": coercion_score, "top_tokens": [], "top_features": []}
            )
            p_text_ml = float(text_ml_res["probability"])
            if coercion_score >= 0.45:
                text_combined = max(coercion_score, 0.55 * coercion_score + 0.45 * p_text_ml)
            else:
                text_combined = 0.65 * p_text_ml + 0.35 * coercion_score
        else:
            p_text_ml = 0.0
            text_combined = 0.0
            text_ml_res = {"probability": 0.0, "top_tokens": [], "top_features": []}

        # Multi-channel fusion: Noisy-OR when both URL and text exist; single-channel otherwise
        has_url = len(url_analyses) > 0
        has_text = bool(text_for_analysis)
        header_score = float(email_res.get("header_score", 0.0))
        if has_url and has_text:
            fused = 1.0 - (1.0 - 0.90 * max_url_combined) * (1.0 - 0.88 * text_combined)
            if max_url_combined < 0.20 and text_combined < 0.25:
                fused = max(max_url_combined, text_combined) * 0.95
        elif has_url:
            fused = max_url_combined
        elif has_text:
            fused = text_combined
        else:
            fused = 0.0

        if header_score > 0.0:
            fused = max(fused, header_score) if header_score >= 0.45 else max(fused, 0.5 * fused + 0.5 * header_score)

        if has_critical_spoof:
            fused = max(fused, 0.88)

        if coercion_res["category_scores"].get("coercion_sextortion", 0.0) >= 0.40:
            fused = max(fused, 0.86)

        risk_score = min(99.0, max(1.0 if (has_url or has_text or header_score > 0) else 0.0, round(fused * 100.0, 1)))

        if risk_score >= 80.0:
            verdict = "Critical Threat"
            verdict_level = "critical"
        elif risk_score >= 55.0:
            verdict = "High Risk"
            verdict_level = "high"
        elif risk_score >= 28.0:
            verdict = "Caution / Verify"
            verdict_level = "medium"
        else:
            verdict = "Low Risk"
            verdict_level = "low"

        margin = abs(fused - 0.5) * 2.0
        confidence = "High" if margin >= 0.55 else ("Moderate" if margin >= 0.25 else "Borderline")

        cats = coercion_res["category_scores"]
        top_cat = max(cats.items(), key=lambda kv: kv[1])[0] if any(cats.values()) else ""
        if has_critical_spoof:
            primary_threat = "homoglyph_or_brand_spoof"
        elif header_score >= 0.45:
            primary_threat = "email_header_spoof"
        elif top_cat:
            primary_threat = top_cat
        elif max_url_combined >= 0.55:
            primary_threat = "suspicious_url"
        else:
            primary_threat = "general"

        # Live baseline comparison for real-time ablation demo
        kw_score = round(keyword_baseline_score(text_for_analysis) * 100.0, 1) if text_for_analysis else None
        naive_url_pct: float | None = None
        if candidate_urls and self.naive_url_model is not None:
            naive_url_pct = round(
                max(
                    float(self.naive_url_model.predict_one(u, {})["probability"]) * 100.0
                    for u in candidate_urls
                ),
                1,
            )

        return {
            "risk_score": risk_score,
            "verdict": verdict,
            "verdict_level": verdict_level,
            "confidence": confidence,
            "primary_threat": primary_threat,
            "pii_redaction": {
                "masked_text": pii.masked_text,
                "counts": pii.counts,
                "total_redacted": pii.total_redacted,
            },
            "channels": {
                "url_ml": round(max_url_ml * 100.0, 1),
                "url_forensics": round(max_url_forensic * 100.0, 1),
                "text_ml": round(p_text_ml * 100.0, 1),
                "coercion_taxonomy": round(coercion_score * 100.0, 1),
                "email_headers": round(header_score * 100.0, 1),
            },
            "urls": url_analyses,
            "email_forensics": email_res,
            "coercion": coercion_res,
            "baseline_comparison": {
                "legacy_keywords_pct": kw_score,
                "naive_raw_url_pct": naive_url_pct,
                "shieldlocal_pct": risk_score,
            },
            "text_explanations": {
                "top_tokens": text_ml_res["top_tokens"],
                "top_features": text_ml_res["top_features"],
            },
            "privacy_guarantees": {
                "zero_cloud_calls": True,
                "zero_url_fetching": True,
                "pii_masked_locally": True,
                "model_loaded": bool(self.url_model and self.text_model),
            },
        }
