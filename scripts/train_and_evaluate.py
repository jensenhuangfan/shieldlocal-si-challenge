"""Train ShieldLocal models, run scientific ablation & adversarial stress benchmarks, and export charts.

Outputs:
- artifacts/shieldlocal_model.json
- artifacts/benchmarks.json
- shieldlocal/static/charts/chart_ablation_f1.png
- shieldlocal/static/charts/chart_bias_discovery.png
- shieldlocal/static/charts/chart_confusion_roc.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from shieldlocal.coercion_taxonomy import analyze_coercion
from shieldlocal.datasets import (
    get_stress_test_cases,
    load_uci_phiusiil_urls,
    load_uci_sms,
)
from shieldlocal.ml_pipeline import (
    ARTIFACTS_DIR,
    MODEL_ARTIFACT_PATH,
    JsonLinearTfidfModel,
    ShieldLocalEngine,
    clean_text_for_ml,
    keyword_baseline_score,
    normalize_url_for_ml,
)
from shieldlocal.url_forensics import analyze_url

CHARTS_DIR = ROOT_DIR / "shieldlocal" / "static" / "charts"
BENCHMARKS_PATH = ARTIFACTS_DIR / "benchmarks.json"


def _compute_metrics(y_true: list[int] | np.ndarray, probs: list[float] | np.ndarray, threshold: float = 0.5) -> dict[str, object]:
    yt = np.asarray(y_true, dtype=int)
    pr = np.asarray(probs, dtype=float)
    preds = (pr >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, preds, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    auc = float(roc_auc_score(yt, pr)) if len(np.unique(yt)) > 1 else 0.0
    return {
        "accuracy": round(float(accuracy_score(yt, preds)) * 100, 2),
        "precision": round(float(precision_score(yt, preds, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(yt, preds, zero_division=0)) * 100, 2),
        "f1": round(float(f1_score(yt, preds, zero_division=0)) * 100, 2),
        "roc_auc": round(auc, 4),
        "fpr": round(fpr * 100, 2),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _keyword_baseline_probs(texts: list[str]) -> list[float]:
    return [keyword_baseline_score(t) for t in texts]


def _augment_benign_url_paths(urls: list[str], labels: list[int], fraction: float = 0.35) -> list[str]:
    """Add synthetic benign deep-path variations ONLY on benign training URLs to remove bare-root path bias."""
    rng = np.random.default_rng(42)
    sample_paths = [
        "/about/index.html",
        "/docs/getting-started/overview",
        "/courses/computer-science/syllabus.pdf",
        "/help/contact-us",
        "/portal/student-handbook/2026",
        "/research/publications/annual-report",
    ]
    out = list(urls)
    for idx, (u, y) in enumerate(zip(urls, labels)):
        if y == 0 and rng.random() < fraction:
            suffix = sample_paths[idx % len(sample_paths)]
            out[idx] = u.rstrip("/") + suffix
    return out


def _plot_ablation_chart(url_compare: dict[str, dict], text_compare: dict[str, dict], out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    # Left: URL Stress Test (F1 vs False Positive Rate on Benign Deep Links)
    ax = axes[0]
    ax.set_facecolor("#1e293b")
    labels_u = ["Naive Raw\nFull-URL ML", "Static URL\nForensics", "De-Biased\nURL ML", "ShieldLocal\nHybrid URL"]
    f1_u = [
        url_compare["naive_raw_ml_stress"]["f1"],
        url_compare["forensics_only_stress"]["f1"],
        url_compare["debiased_ml_stress"]["f1"],
        url_compare["hybrid_url_stress"]["f1"],
    ]
    fpr_u = [
        url_compare["naive_raw_ml_stress"]["fpr"],
        url_compare["forensics_only_stress"]["fpr"],
        url_compare["debiased_ml_stress"]["fpr"],
        url_compare["hybrid_url_stress"]["fpr"],
    ]
    x = np.arange(len(labels_u))
    w = 0.36
    b1 = ax.bar(x - w / 2, f1_u, w, label="F1 Score (%) — Higher Better", color="#38bdf8")
    b2 = ax.bar(x + w / 2, fpr_u, w, label="Benign Deep-Link FPR (%) — Lower Better", color="#f87171")
    ax.set_title("URL Ablation: Real-World Deep Links & Homoglyphs", fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_u, fontsize=9)
    ax.set_ylim(0, 130)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#0f172a")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

    # Right: Text Stress Test (Legacy UCI SMS vs AI-Polished Scams)
    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    labels_t = ["Legacy\nKeywords", "UCI SMS-Only\nML Baseline", "Coercion\nTaxonomy", "ShieldLocal\nHybrid Text"]
    sms_f1 = [
        text_compare["keyword_sms"]["f1"],
        text_compare["sms_ml_sms"]["f1"],
        text_compare["coercion_sms"]["f1"],
        text_compare["hybrid_sms"]["f1"],
    ]
    ai_f1 = [
        text_compare["keyword_stress"]["f1"],
        text_compare["sms_ml_stress"]["f1"],
        text_compare["coercion_stress"]["f1"],
        text_compare["hybrid_stress"]["f1"],
    ]
    x2 = np.arange(len(labels_t))
    b3 = ax2.bar(x2 - w / 2, sms_f1, w, label="UCI SMS Test F1 (%)", color="#94a3b8")
    b4 = ax2.bar(x2 + w / 2, ai_f1, w, label="AI-Polished Youth/Senior Scam F1 (%)", color="#34d399")
    ax2.set_title("Text Ablation: Legacy SMS vs. AI-Polished Scams", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_t, fontsize=9)
    ax2.set_ylim(0, 130)
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#0f172a")
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_bias_discovery(raw_stats: dict[str, int], naive_stress: dict, hybrid_stress: dict, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    ax1 = axes[0]
    ax1.set_facecolor("#1e293b")
    phish_total = max(raw_stats["raw_phishing"], 1)
    legit_total = max(raw_stats["raw_legit"], 1)
    categories = ["HTTP Scheme\n(http://)", "Non-Root Path\n(/login, /page)"]
    phish_pct = [
        raw_stats["raw_phish_http"] / phish_total * 100,
        raw_stats["raw_phish_with_path"] / phish_total * 100,
    ]
    legit_pct = [
        raw_stats["raw_legit_http"] / legit_total * 100,
        raw_stats["raw_legit_with_path"] / legit_total * 100,
    ]
    x = np.arange(len(categories))
    w = 0.34
    p_bars = ax1.bar(x - w / 2, phish_pct, w, label="PhiUSIIL Phishing (n=100,945)", color="#fb923c")
    l_bars = ax1.bar(x + w / 2, legit_pct, w, label="PhiUSIIL Legitimate (n=134,850)", color="#38bdf8")
    ax1.set_title("Shortcut Bias Found in Raw UCI PhiUSIIL", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylabel("Share of URLs (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9)
    ax1.set_ylim(0, 68)
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(loc="upper right", fontsize=8, facecolor="#0f172a")
    for bar in list(p_bars) + list(l_bars):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    metrics = ["Legit Deep-Link\nFalse Positive Rate", "Overall Stress\nAccuracy", "Adversarial Attack\nRecall"]
    naive_vals = [naive_stress["fpr"], naive_stress["accuracy"], naive_stress["recall"]]
    shield_vals = [hybrid_stress["fpr"], hybrid_stress["accuracy"], hybrid_stress["recall"]]
    x2 = np.arange(len(metrics))
    n_bars = ax2.bar(x2 - w / 2, naive_vals, w, label="Naive Raw-URL Classifier", color="#f87171")
    s_bars = ax2.bar(x2 + w / 2, shield_vals, w, label="ShieldLocal De-Biased Hybrid", color="#34d399")
    ax2.set_title("Impact of De-Biasing on Real-World Links", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=8.8)
    ax2.set_ylim(0, 130)
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(loc="upper left", fontsize=8, facecolor="#0f172a")
    for bar in list(n_bars) + list(s_bars):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_confusion_and_roc(
    y_url_test: np.ndarray,
    p_url_test: np.ndarray,
    y_stress: list[int],
    p_stress: list[float],
    out_path: Path,
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    # Left: ROC Curve on De-Biased HTTPS PhiUSIIL Held-out Split
    ax1 = axes[0]
    ax1.set_facecolor("#1e293b")
    fpr, tpr, _ = roc_curve(y_url_test, p_url_test)
    auc = roc_auc_score(y_url_test, p_url_test)
    ax1.plot(fpr, tpr, color="#38bdf8", lw=2.3, label=f"De-Biased URL Model (AUC = {auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="#64748b", ls="--", lw=1.2, label="Random Chance")
    ax1.set_title("ROC Curve — Held-Out HTTPS PhiUSIIL Split", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(loc="lower right", fontsize=8.5, facecolor="#0f172a")
    ax1.grid(alpha=0.2)

    # Right: End-to-End Confusion Matrix on Modern Adversarial Stress Suite
    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    preds = [1 if p >= 0.45 else 0 for p in p_stress]
    cm = confusion_matrix(y_stress, preds, labels=[0, 1])
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_title("End-to-End Confusion Matrix (Modern Stress Suite)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Predicted Safe", "Predicted Threat"], fontsize=9)
    ax2.set_yticklabels(["Actual Safe", "Actual Threat"], fontsize=9)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "#0f172a" if cm[i, j] < thresh else "white"
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=15, fontweight="bold", color=color)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    print("[1/5] Loading UCI PhiUSIIL & SMS Spam datasets...")
    raw_urls, raw_labels, raw_stats = load_uci_phiusiil_urls(max_per_class=12000, debias_https_bare=False, seed=42)
    deb_urls, deb_labels, _ = load_uci_phiusiil_urls(max_per_class=20000, debias_https_bare=True, seed=42)
    sms_texts, sms_labels = load_uci_sms()
    stress_cases = get_stress_test_cases()

    print(f"      Raw PhiUSIIL sample: {len(raw_urls):,} | De-biased HTTPS PhiUSIIL: {len(deb_urls):,} | SMS: {len(sms_texts):,}")

    # ------------------------------------------------------------------
    # Experiment A: Naive Raw URL ML vs De-Biased URL ML + Hybrid
    # ------------------------------------------------------------------
    print("[2/5] Running URL shortcut-bias & de-biasing ablation...")
    ru_train, ru_test, ry_train, ry_test = train_test_split(
        raw_urls, raw_labels, test_size=0.20, random_state=42, stratify=raw_labels
    )
    naive_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=8000, sublinear_tf=True)
    x_ru_tr = naive_vec.fit_transform(ru_train)
    x_ru_te = naive_vec.transform(ru_test)
    naive_clf = LogisticRegression(C=2.0, max_iter=500)
    naive_clf.fit(x_ru_tr, ry_train)
    naive_raw_test_metrics = _compute_metrics(ry_test, naive_clf.predict_proba(x_ru_te)[:, 1])

    # Export pure-JSON naive raw-URL reference model so live Baseline Lab runs authentic predictions
    ru_tr_sub, ru_val_sub, ry_tr_sub, ry_val_sub = train_test_split(
        ru_train, ry_train, test_size=0.15, random_state=42, stratify=ry_train
    )
    naive_url_json_model = JsonLinearTfidfModel.train(
        ru_tr_sub,
        [{} for _ in ru_tr_sub],
        np.array(ry_tr_sub),
        ru_val_sub,
        [{} for _ in ru_val_sub],
        np.array(ry_val_sub),
        analyzer="char",
        ngram_range=(3, 5),
        max_features=5000,
        c_reg=2.0,
    )

    # De-biased split: Train (70%), Val calibration (15%), Test (15%)
    du_tr_val, du_test, dy_tr_val, dy_test = train_test_split(
        deb_urls, deb_labels, test_size=0.15, random_state=42, stratify=deb_labels
    )
    du_train, du_val, dy_train, dy_val = train_test_split(
        du_tr_val, dy_tr_val, test_size=0.1765, random_state=42, stratify=dy_tr_val
    )
    # Augment benign training URLs with benign deep paths (never touching test/stress cases)
    du_train_aug = _augment_benign_url_paths(du_train, dy_train, fraction=0.35)

    du_train_norm = [normalize_url_for_ml(u) for u in du_train_aug]
    du_val_norm = [normalize_url_for_ml(u) for u in du_val]
    du_test_norm = [normalize_url_for_ml(u) for u in du_test]

    du_train_dense = [analyze_url(u).features for u in du_train_aug]
    du_val_dense = [analyze_url(u).features for u in du_val]
    du_test_dense = [analyze_url(u).features for u in du_test]

    url_model = JsonLinearTfidfModel.train(
        du_train_norm,
        du_train_dense,
        np.array(dy_train),
        du_val_norm,
        du_val_dense,
        np.array(dy_val),
        analyzer="char",
        ngram_range=(3, 5),
        max_features=7000,
        c_reg=2.0,
    )

    p_deb_test = [
        float(url_model.predict_one(txt, feats)["probability"])
        for txt, feats in zip(du_test_norm, du_test_dense)
    ]
    debiased_url_test_metrics = _compute_metrics(dy_test, p_deb_test)

    # Evaluate URL methods on held-out Stress Test cases that include URLs
    url_stress = [c for c in stress_cases if str(c.get("url", "")).strip()]
    y_url_stress = [int(c["label"]) for c in url_stress]
    stress_urls = [str(c["url"]) for c in url_stress]

    p_naive_stress = list(naive_clf.predict_proba(naive_vec.transform(stress_urls))[:, 1])
    p_forensic_stress = [analyze_url(u).forensic_score for u in stress_urls]
    p_deb_stress = [
        float(url_model.predict_one(normalize_url_for_ml(u), analyze_url(u).features)["probability"])
        for u in stress_urls
    ]

    # ------------------------------------------------------------------
    # Experiment B: Text ML on UCI SMS + Coercion Hybrid on Stress Test
    # ------------------------------------------------------------------
    print("[3/5] Training calibrated SMS/scam text model & evaluating coercion fusion...")
    t_tr_val, t_test, ty_tr_val, ty_test = train_test_split(
        sms_texts, sms_labels, test_size=0.20, random_state=42, stratify=sms_labels
    )
    t_train, t_val, ty_train, ty_val = train_test_split(
        t_tr_val, ty_tr_val, test_size=0.15, random_state=42, stratify=ty_tr_val
    )

    t_train_clean = [clean_text_for_ml(t) for t in t_train]
    t_val_clean = [clean_text_for_ml(t) for t in t_val]
    t_test_clean = [clean_text_for_ml(t) for t in t_test]

    t_train_dense = [analyze_coercion(t)["features"] for t in t_train]
    t_val_dense = [analyze_coercion(t)["features"] for t in t_val]
    t_test_dense = [analyze_coercion(t)["features"] for t in t_test]

    text_model = JsonLinearTfidfModel.train(
        t_train_clean,
        t_train_dense,
        np.array(ty_train),
        t_val_clean,
        t_val_dense,
        np.array(ty_val),
        analyzer="word",
        ngram_range=(1, 2),
        max_features=8000,
        c_reg=2.5,
    )

    p_sms_ml = [
        float(text_model.predict_one(txt, feats)["probability"])
        for txt, feats in zip(t_test_clean, t_test_dense)
    ]
    p_sms_kw = _keyword_baseline_probs(t_test)
    p_sms_coercion = [float(analyze_coercion(t)["coercion_score"]) for t in t_test]

    engine = ShieldLocalEngine(
        url_model=url_model,
        text_model=text_model,
        naive_url_model=naive_url_json_model,
        metadata={
            "url_train_samples": len(du_train_aug),
            "url_test_samples": len(du_test),
            "sms_train_samples": len(t_train),
            "sms_test_samples": len(t_test),
            "raw_phiusiil_stats": raw_stats,
        },
    )
    engine.save(MODEL_ARTIFACT_PATH)

    p_sms_hybrid = [float(engine.analyze(text=t)["channels"]["text_ml"]) / 100.0 for t in t_test]
    # Hybrid text probability combining text ML + coercion directly
    p_sms_hybrid_fused = [
        max(c, 0.55 * c + 0.45 * m) if c >= 0.45 else (0.65 * m + 0.35 * c)
        for m, c in zip(p_sms_ml, p_sms_coercion)
    ]

    # Stress-test text comparison (all 22 stress cases)
    y_text_stress = [int(c["label"]) for c in stress_cases]
    stress_texts = [str(c["text"]) for c in stress_cases]
    p_kw_stress = _keyword_baseline_probs(stress_texts)
    p_text_ml_stress = [
        float(text_model.predict_one(clean_text_for_ml(t), analyze_coercion(t)["features"])["probability"])
        for t in stress_texts
    ]
    p_coercion_stress = [float(analyze_coercion(t)["coercion_score"]) for t in stress_texts]
    p_hybrid_text_stress = [
        max(c, 0.55 * c + 0.45 * m) if c >= 0.45 else (0.65 * m + 0.35 * c)
        for m, c in zip(p_text_ml_stress, p_coercion_stress)
    ]

    # ------------------------------------------------------------------
    # Experiment C: Full End-to-End Multi-Modal Hybrid + Latency
    # ------------------------------------------------------------------
    print("[4/5] Running full end-to-end multi-modal evaluation & latency check...")
    t0 = time.perf_counter()
    e2e_results = [engine.analyze(text=str(c["text"]), url=str(c["url"])) for c in stress_cases]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_latency_ms = round(elapsed_ms / max(len(stress_cases), 1), 2)

    p_hybrid_url_stress = [
        float(engine.analyze(url=str(c["url"]))["risk_score"]) / 100.0
        for c in url_stress
    ]
    p_e2e_stress = [float(res["risk_score"]) / 100.0 for res in e2e_results]

    url_compare = {
        "naive_raw_ml_raw_test": naive_raw_test_metrics,
        "debiased_ml_heldout_test": debiased_url_test_metrics,
        "naive_raw_ml_stress": _compute_metrics(y_url_stress, p_naive_stress),
        "forensics_only_stress": _compute_metrics(y_url_stress, p_forensic_stress, threshold=0.35),
        "debiased_ml_stress": _compute_metrics(y_url_stress, p_deb_stress),
        "hybrid_url_stress": _compute_metrics(y_url_stress, p_hybrid_url_stress, threshold=0.45),
    }

    text_compare = {
        "keyword_sms": _compute_metrics(ty_test, p_sms_kw),
        "sms_ml_sms": _compute_metrics(ty_test, p_sms_ml),
        "coercion_sms": _compute_metrics(ty_test, p_sms_coercion, threshold=0.35),
        "hybrid_sms": _compute_metrics(ty_test, p_sms_hybrid_fused),
        "keyword_stress": _compute_metrics(y_text_stress, p_kw_stress),
        "sms_ml_stress": _compute_metrics(y_text_stress, p_text_ml_stress),
        "coercion_stress": _compute_metrics(y_text_stress, p_coercion_stress, threshold=0.35),
        "hybrid_stress": _compute_metrics(y_text_stress, p_hybrid_text_stress, threshold=0.40),
    }

    e2e_metrics = _compute_metrics(y_text_stress, p_e2e_stress, threshold=0.45)

    # Generate high-DPI matplotlib charts
    print("[5/5] Generating publication-ready matplotlib charts...")
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    _plot_ablation_chart(url_compare, text_compare, CHARTS_DIR / "chart_ablation_f1.png")
    _plot_bias_discovery(
        raw_stats,
        url_compare["naive_raw_ml_stress"],
        url_compare["hybrid_url_stress"],
        CHARTS_DIR / "chart_bias_discovery.png",
    )
    _plot_confusion_and_roc(
        np.array(dy_test),
        np.array(p_deb_test),
        y_text_stress,
        p_e2e_stress,
        CHARTS_DIR / "chart_confusion_roc.png",
    )

    benchmarks_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "avg_inference_latency_ms": avg_latency_ms,
        "dataset_summary": {
            "uci_phiusiil_total": raw_stats["raw_total"],
            "uci_phiusiil_bias": {
                "raw_legit_http_pct": round(raw_stats["raw_legit_http"] / max(raw_stats["raw_legit"], 1) * 100, 2),
                "raw_legit_with_path_pct": round(raw_stats["raw_legit_with_path"] / max(raw_stats["raw_legit"], 1) * 100, 2),
                "raw_phish_http_pct": round(raw_stats["raw_phish_http"] / max(raw_stats["raw_phishing"], 1) * 100, 2),
                "raw_phish_with_path_pct": round(raw_stats["raw_phish_with_path"] / max(raw_stats["raw_phishing"], 1) * 100, 2),
            },
            "debiased_https_url_train": len(du_train_aug),
            "debiased_https_url_val": len(du_val),
            "debiased_https_url_test": len(du_test),
            "uci_sms_total": len(sms_texts),
            "stress_suite_total": len(stress_cases),
        },
        "url_ablation": url_compare,
        "text_ablation": text_compare,
        "end_to_end_stress": e2e_metrics,
        "stress_case_details": [
            {
                "id": c["id"],
                "category": c["category"],
                "actual_label": int(c["label"]),
                "risk_score": res["risk_score"],
                "verdict": res["verdict"],
            }
            for c, res in zip(stress_cases, e2e_results)
        ],
        "competitor_matrix": [
            {
                "tool": "Cloud LLM Chatbots (ChatGPT / Gemini Web)",
                "on_device_privacy": "No (sends private DMs to cloud)",
                "zero_link_fetch": "Varies",
                "homoglyph_diff": "No visual codepoint diff",
                "youth_scam_calibration": "Unverified / uncalibrated",
                "latency": "1,500–4,000 ms",
            },
            {
                "tool": "Static Blocklists (Safe Browsing / PhishTank)",
                "on_device_privacy": "Partial (hash prefix queries)",
                "zero_link_fetch": "Yes",
                "homoglyph_diff": "No (misses zero-day domains)",
                "youth_scam_calibration": "URLs only (ignores coercion text)",
                "latency": "50–200 ms",
            },
            {
                "tool": "Legacy Keyword Spam Filters",
                "on_device_privacy": "Yes",
                "zero_link_fetch": "Yes",
                "homoglyph_diff": "No",
                "youth_scam_calibration": "Fails on clean AI grammar",
                "latency": "< 1 ms",
            },
            {
                "tool": "ShieldLocal (Our Hybrid Engine)",
                "on_device_privacy": "100% On-Device + PII Redaction",
                "zero_link_fetch": "Yes (100% static forensics)",
                "homoglyph_diff": "Yes (Cyrillic/Greek/Punycode diff)",
                "youth_scam_calibration": "Calibrated + Coercion Taxonomy",
                "latency": f"{avg_latency_ms} ms",
            },
        ],
    }
    BENCHMARKS_PATH.write_text(json.dumps(benchmarks_payload, indent=2), encoding="utf-8")

    print("\n=== Key Benchmark Results ===")
    print("Raw PhiUSIIL Naive Test Acc/F1:", naive_raw_test_metrics["accuracy"], naive_raw_test_metrics["f1"])
    print("Naive Raw ML on Stress Suite (F1 / Deep-Link FPR):", url_compare["naive_raw_ml_stress"]["f1"], url_compare["naive_raw_ml_stress"]["fpr"])
    print("De-Biased HTTPS PhiUSIIL Held-Out Test (F1 / ROC-AUC):", debiased_url_test_metrics["f1"], debiased_url_test_metrics["roc_auc"])
    print("ShieldLocal Hybrid URL Stress (F1 / Deep-Link FPR):", url_compare["hybrid_url_stress"]["f1"], url_compare["hybrid_url_stress"]["fpr"])
    print("SMS-Only ML on AI-Polished Scams (F1):", text_compare["sms_ml_stress"]["f1"])
    print("ShieldLocal Hybrid Text on AI-Polished Scams (F1):", text_compare["hybrid_stress"]["f1"])
    print("End-to-End Multi-Modal Stress Suite (Acc / F1 / FPR):", e2e_metrics["accuracy"], e2e_metrics["f1"], e2e_metrics["fpr"])
    print(f"Average inference latency: {avg_latency_ms} ms")


if __name__ == "__main__":
    main()
