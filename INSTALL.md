# ShieldLocal — Installation & Setup Guide

Follow these steps on any Windows PC (Python 3.11+ and Chrome/Edge installed) to run ShieldLocal from scratch.

---

## 1. Clone This Repository
```powershell
git clone <PUBLIC_REPO_URL>
cd "SI Challange"
```

## 2. Create a Python Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Run Immediately Using Pre-Trained Artifacts
The repository already includes the trained JSON models (`artifacts/shieldlocal_model.json`) and benchmark metrics (`artifacts/benchmarks.json`), so you can start right away:

```powershell
# Run all 11 automated tests
.\.venv\Scripts\python.exe -m pytest -v

# Start the local web server (strictly 127.0.0.1:8765)
.\.venv\Scripts\python.exe -u -m shieldlocal.server
```
Then open **http://127.0.0.1:8765** in Google Chrome.

---

## 4. (Optional) Re-Download Raw UCI Datasets & Re-Train From Scratch
Raw datasets are excluded from Git (`data/raw/*`) to keep the repository lightweight. To download them and regenerate all models and charts from scratch:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_datasets.py
.\.venv\Scripts\python.exe -u scripts\train_and_evaluate.py
```
This downloads:
- UCI ML Repository #228 (`SMSSpamCollection`, 5,574 messages)
- UCI ML Repository #967 (`PhiUSIIL_Phishing_URL_Dataset.csv`, 235,795 URLs)

And outputs:
- `artifacts/shieldlocal_model.json`
- `artifacts/benchmarks.json`
- `shieldlocal/static/charts/chart_bias_discovery.png`
- `shieldlocal/static/charts/chart_ablation_f1.png`
- `shieldlocal/static/charts/chart_confusion_roc.png`

---

## 5. Load the Chrome Extension (Manifest V3)
1. Make sure the ShieldLocal server is running (`.\.venv\Scripts\python.exe -u -m shieldlocal.server`).
2. Open `chrome://extensions` in Google Chrome.
3. Toggle **Developer mode** ON (top right).
4. Click **Load unpacked** and select the `extension` folder inside this project.
5. Pin **ShieldLocal** in the toolbar:
   - Click the icon to inspect the active tab URL or click **Scan Page Links** to scan up to 30 links on the open page.
   - Right-click any link or highlighted text on a webpage and choose **Inspect Link / Selected Text with ShieldLocal (Offline)**.
*(Whenever you pull updates to `extension/`, click the circular reload icon on the ShieldLocal card in `chrome://extensions`.)*

---

