"""Download and verify public open-source datasets for ShieldLocal.

Datasets:
1. UCI ML Repository #228: SMS Spam Collection (5,574 labeled SMS messages)
2. UCI ML Repository #967: PhiUSIIL Phishing URL Dataset (~235k labeled URLs)
3. Optional held-out active phishing URLs from OpenPhish public feed (openphish.com/feed.txt)

All zip extractions validate member paths against directory traversal.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"

UCI_SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
UCI_URL_DATASET = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
OPENPHISH_FEED_URL = "https://openphish.com/feed.txt"

MAX_DOWNLOAD_BYTES = 150 * 1024 * 1024  # 150 MB hard cap


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 60) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest.name} ({dest.stat().st_size:,} bytes)")
        return True

    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS URL: {url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ShieldLocal-DatasetFetcher/1.0 (+https://127.0.0.1)"},
    )
    print(f"[fetch] Downloading {url} ...")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = 0
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        tmp.unlink(missing_ok=True)
                        raise ValueError(f"Download exceeded safety limit ({MAX_DOWNLOAD_BYTES} bytes)")
                    out.write(chunk)
            os.replace(tmp, dest)
        print(f"[ok] Saved {dest.name} ({dest.stat().st_size:,} bytes)")
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[warn] Could not download {url}: {exc}")
        return False


def safe_extract_zip(zip_path: Path, extract_dir: Path) -> list[Path]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = extract_dir.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (resolved_root / member.filename).resolve()
            # Guard against zip-slip path traversal
            if not str(target).startswith(str(resolved_root) + os.sep):
                raise ValueError(f"Blocked unsafe zip path: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(target)
    return extracted


def inspect_sms(sms_path: Path) -> dict:
    total = 0
    spam = 0
    ham = 0
    with sms_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2:
                continue
            total += 1
            if parts[0].strip().lower() == "spam":
                spam += 1
            else:
                ham += 1
    return {"path": str(sms_path.relative_to(ROOT_DIR)), "total": total, "spam": spam, "ham": ham}


def inspect_phiusiil(csv_path: Path) -> dict:
    total = 0
    phishing = 0
    legit = 0
    columns: list[str] = []
    sample_phish: list[str] = []
    sample_legit: list[str] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        for row in reader:
            total += 1
            # PhiUSIIL convention: label 1 = legitimate, 0 = phishing! Verify carefully.
            raw_label = str(row.get("label", "")).strip()
            url = row.get("URL", "")
            if raw_label == "0":
                phishing += 1
                if len(sample_phish) < 5:
                    sample_phish.append(url)
            elif raw_label == "1":
                legit += 1
                if len(sample_legit) < 5:
                    sample_legit.append(url)
    return {
        "path": str(csv_path.relative_to(ROOT_DIR)),
        "columns": columns[:12],
        "num_columns": len(columns),
        "total": total,
        "label_0_count": phishing,
        "label_1_count": legit,
        "sample_label_0": sample_phish,
        "sample_label_1": sample_legit,
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {}

    # 1. UCI SMS Spam Collection
    sms_zip = RAW_DIR / "sms_spam_collection.zip"
    if download_file(UCI_SMS_URL, sms_zip):
        extracted = safe_extract_zip(sms_zip, RAW_DIR / "sms_spam")
        sms_file = next((p for p in extracted if p.name == "SMSSpamCollection"), None)
        if sms_file:
            manifest["uci_sms_spam"] = {
                "source_url": UCI_SMS_URL,
                "zip_sha256": sha256_file(sms_zip),
                **inspect_sms(sms_file),
            }

    # 2. UCI PhiUSIIL Phishing URL Dataset
    url_zip = RAW_DIR / "phiusiil_phishing_url.zip"
    if download_file(UCI_URL_DATASET, url_zip):
        extracted = safe_extract_zip(url_zip, RAW_DIR / "phiusiil")
        csv_file = next((p for p in extracted if p.suffix.lower() == ".csv"), None)
        if csv_file:
            manifest["uci_phiusiil"] = {
                "source_url": UCI_URL_DATASET,
                "zip_sha256": sha256_file(url_zip),
                **inspect_phiusiil(csv_file),
            }

    # 3. OpenPhish live public feed (extra held-out verification URLs)
    openphish_txt = RAW_DIR / "openphish_feed.txt"
    if download_file(OPENPHISH_FEED_URL, openphish_txt, timeout=20):
        urls = [
            line.strip()
            for line in openphish_txt.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip().startswith(("http://", "https://"))
        ]
        manifest["openphish_feed"] = {
            "source_url": OPENPHISH_FEED_URL,
            "sha256": sha256_file(openphish_txt),
            "count": len(urls),
            "samples": urls[:5],
        }

    manifest_path = RAW_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== Dataset Manifest Summary ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
