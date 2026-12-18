# ShieldLocal — On-Device Phishing, Scam & Homoglyph Inspector

**ShieldLocal** is a privacy-preserving, 100% local security assistant built for the **Presidential SI Challenge (High School Standard Track — Track 1)**. It protects students, families, and older adults against AI-polished phishing, fake FAFSA/scholarship fees, teen job check scams, extortion DMs, `.eml` email header spoofing, and Unicode homoglyph link spoofing—without ever transmitting personal messages to cloud servers or opening untrusted links.

## Key Features
- **Zero-Cloud & Zero-Fetch Architecture:** Runs strictly on `127.0.0.1:8765` with automatic local PII masking (SSNs, Luhn-checked payment cards, phones, emails, student IDs) and static URL inspection.
- **Unicode Homoglyph & Lookalike Comparator:** Decodes Punycode (`xn--`), flags Cyrillic/Greek confusable codepoints side-by-side against official domains, and detects brand-in-subdomain impersonation and disposable free hosting.
- **RFC-5322 / `.eml` Email Header Forensics:** Detects `From` vs. `Reply-To` / `Return-Path` mismatches, brand display-name spoofing, and `SPF`/`DKIM`/`DMARC` failures.
- **De-Biased Multi-Modal SI + Live Baseline Lab:** Combines calibrated character/word n-gram TF-IDF models with a 6-vector coercion taxonomy and executes real legacy baselines live side-by-side.
- **Pure-JSON Auditable Models:** Zero `pickle`/`joblib` deserialization risks; sub-millisecond CPU inference (`0.91 ms` avg).
- **Manifest V3 Chrome Extension:** Right-click link/text inspection and one-click **Scan Page Links** (up to 30 links per active tab, no `<all_urls>` permission).

## Quick Start
1. **Create a virtual environment & install dependencies (Python 3.11+):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Run automated tests:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
3. **Start the local web dashboard (`http://127.0.0.1:8765`):**
   ```powershell
   .\.venv\Scripts\python.exe -u -m shieldlocal.server
   ```
4. **Load the Chrome Extension:**
   - Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension/`.
5. **(Optional) Re-fetch UCI datasets & re-train from scratch:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\fetch_datasets.py
   .\.venv\Scripts\python.exe -u scripts\train_and_evaluate.py
   ```

## Verified Benchmarks Summary
- **UCI PhiUSIIL Bias Audit (235,795 URLs):** 0.0% of legitimate rows used HTTP or non-root paths vs. 51.26% HTTP / 28.22% paths in phishing rows. De-biasing cut real-world deep-link false-positive rate from **100.0% -> 0.0%**.
- **Held-Out De-Biased HTTPS PhiUSIIL (n=6,000):** **97.82% accuracy**, **97.78% F1**, **0.9932 ROC-AUC**, **0.73% FPR**.
- **Held-Out UCI SMS Spam (n=1,115):** **98.48% accuracy**, **94.04% F1**, **0.21% FPR**.
- **22-Case Modern Youth/Adversarial Stress Suite:** **100.0% accuracy**, **100.0% F1**, **0.0% FPR**, **0.91 ms** average latency.

## Transparency & Tool Disclosure
- **Datasets:** UCI ML Repository #967 (PhiUSIIL Phishing URL Dataset) and UCI ML Repository #228 (SMS Spam Collection).
- **Open-Source Libraries:** `scikit-learn`, `Flask`, `pydantic`, `matplotlib`, `numpy`, `scipy`, `pytest`, `Pillow`.
- **SI Coding & Research Assistance:** Antigravity AI Assistant (used under student direction for architecture, code generation, testing, and documentation; all training, benchmarks, and verification executed locally).
