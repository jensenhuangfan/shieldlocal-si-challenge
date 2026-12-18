"use strict";

const API_BASE = "http://127.0.0.1:8765";
const urlEl = document.getElementById("ext-url");
const textEl = document.getElementById("ext-text");
const inspectBtn = document.getElementById("inspect-btn");
const scanPageBtn = document.getElementById("scan-page-btn");
const openDashBtn = document.getElementById("open-dash-btn");
const errorEl = document.getElementById("ext-error");
const resultEl = document.getElementById("ext-result");
const batchEl = document.getElementById("ext-batch");

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.classList.remove("hidden");
}

function clearError() {
  errorEl.textContent = "";
  errorEl.classList.add("hidden");
}

function renderPopupResult(data) {
  batchEl.classList.add("hidden");
  resultEl.classList.remove("hidden");
  const card = document.getElementById("ext-verdict-card");
  card.className = `verdict-card verdict-${data.verdict_level}`;
  document.getElementById("ext-verdict").textContent = data.verdict;
  document.getElementById("ext-score").textContent = `${data.risk_score}%`;
  document.getElementById("ext-headline").textContent = data.playbook.headline;

  const piiCount = data.pii_redaction.total_redacted || 0;
  document.getElementById("ext-pii").textContent =
    piiCount > 0
      ? `Masked ${piiCount} personal identifier(s) locally before inspection.`
      : "Processed 100% on-device with zero network fetches.";

  const ul = document.getElementById("ext-flags");
  ul.replaceChildren();
  for (const u of data.urls || []) {
    for (const fl of u.flags || []) {
      const li = document.createElement("li");
      li.textContent = `[URL] ${fl.label}`;
      ul.appendChild(li);
    }
  }
  for (const fl of (data.email_forensics && data.email_forensics.flags) || []) {
    const li = document.createElement("li");
    li.textContent = `[Email] ${fl.label}`;
    ul.appendChild(li);
  }
  for (const sp of (data.coercion && data.coercion.spans) || []) {
    const li = document.createElement("li");
    li.textContent = `[Text] ${sp.label}: "${sp.matched_text}"`;
    ul.appendChild(li);
  }
  if (ul.children.length === 0) {
    for (const act of (data.playbook.actions || []).slice(0, 2)) {
      const li = document.createElement("li");
      li.textContent = act;
      ul.appendChild(li);
    }
  }
}

function renderBatchResults(payload) {
  resultEl.classList.add("hidden");
  batchEl.classList.remove("hidden");
  document.getElementById("ext-batch-meta").textContent = `${payload.count} links (${payload.elapsed_ms} ms)`;

  const listEl = document.getElementById("ext-batch-list");
  listEl.replaceChildren();
  for (const item of payload.results || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "batch-row";

    const urlSpan = document.createElement("span");
    urlSpan.className = "batch-url";
    urlSpan.textContent = item.defanged_url || item.raw_url;

    const scoreSpan = document.createElement("span");
    scoreSpan.className = item.risk_score >= 55 ? "badge-crit" : "badge-low";
    scoreSpan.textContent = `${item.risk_score}%`;

    btn.appendChild(urlSpan);
    btn.appendChild(scoreSpan);
    btn.addEventListener("click", () => {
      urlEl.value = item.raw_url;
      runPopupInspection();
    });
    listEl.appendChild(btn);
  }
}

async function runPopupInspection() {
  clearError();
  const url = urlEl.value.trim();
  const text = textEl.value.trim();
  if (!url && !text) {
    showError("Enter a URL or message text to inspect.");
    return;
  }

  inspectBtn.disabled = true;
  inspectBtn.textContent = "Inspecting...";
  try {
    const resp = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-ShieldLocal-Client": "extension",
      },
      body: JSON.stringify({ url, text }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showError(data.error || "Analysis failed.");
      return;
    }
    renderPopupResult(data);
  } catch (_err) {
    showError("ShieldLocal local server not running on 127.0.0.1:8765.");
  } finally {
    inspectBtn.disabled = false;
    inspectBtn.textContent = "Inspect Offline";
  }
}

async function scanActivePageLinks() {
  clearError();
  scanPageBtn.disabled = true;
  scanPageBtn.textContent = "Scanning...";
  try {
    const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    const tab = tabs && tabs[0];
    if (!tab || !tab.id || !tab.url || !/^https?:\/\//i.test(tab.url)) {
      showError("Open an http:// or https:// webpage to scan links on the page.");
      return;
    }
    const execRes = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => {
        const out = [];
        const seen = new Set();
        for (const a of document.querySelectorAll("a[href]")) {
          const href = a.href || "";
          if (/^https?:\/\//i.test(href) && !seen.has(href)) {
            seen.add(href);
            out.push(href);
            if (out.length >= 30) {
              break;
            }
          }
        }
        return out;
      },
    });
    const links = (execRes && execRes[0] && execRes[0].result) || [];
    if (links.length === 0) {
      showError("No external http(s) links found on this tab.");
      return;
    }
    const resp = await fetch(`${API_BASE}/api/analyze-batch`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-ShieldLocal-Client": "extension",
      },
      body: JSON.stringify({ urls: links }),
    });
    const payload = await resp.json();
    if (!resp.ok) {
      showError(payload.error || "Page scan failed.");
      return;
    }
    renderBatchResults(payload);
  } catch (_err) {
    showError("Could not scan page links (check server on 127.0.0.1:8765).");
  } finally {
    scanPageBtn.disabled = false;
    scanPageBtn.textContent = "Scan Page Links";
  }
}

async function initPopup() {
  try {
    const stored = await chrome.storage.session.get("pendingInspection");
    if (stored && stored.pendingInspection) {
      urlEl.value = stored.pendingInspection.url || "";
      textEl.value = stored.pendingInspection.text || "";
      await chrome.storage.session.remove("pendingInspection");
      if (urlEl.value || textEl.value) {
        runPopupInspection();
        return;
      }
    }
  } catch (_e) {
    // Ignore storage unavailability
  }

  try {
    const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tabs && tabs[0] && tabs[0].url && /^https?:\/\//i.test(tabs[0].url)) {
      urlEl.value = tabs[0].url;
    }
  } catch (_e) {
    // Ignore tab query unavailability
  }
}

openDashBtn.addEventListener("click", () => {
  chrome.tabs.create({ url: API_BASE });
});

inspectBtn.addEventListener("click", runPopupInspection);
scanPageBtn.addEventListener("click", scanActivePageLinks);
initPopup();
