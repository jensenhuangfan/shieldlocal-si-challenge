"use strict";

const urlInput = document.getElementById("url-input");
const textInput = document.getElementById("text-input");
const emlFileInput = document.getElementById("eml-file-input");
const analyzeForm = document.getElementById("analyze-form");
const analyzeBtn = document.getElementById("analyze-btn");
const clearBtn = document.getElementById("clear-btn");
const localLlmToggle = document.getElementById("local-llm-toggle");
const copyReportBtn = document.getElementById("copy-report-btn");
const errorBanner = document.getElementById("error-banner");
const emptyState = document.getElementById("empty-state");
const resultContent = document.getElementById("result-content");
const sampleStrip = document.getElementById("sample-strip");

const sessionHistory = [];
let lastRenderedResult = null;

function setText(id, text) {
  const el = document.getElementById(id);
  if (el) {
    el.textContent = text;
  }
}

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tab");
      buttons.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = document.getElementById(`tab-${target}`);
      if (panel) {
        panel.classList.add("active");
      }
    });
  });
}

function setPipelineDone(done) {
  const steps = document.querySelectorAll(".pipe-step");
  steps.forEach((el, idx) => {
    el.classList.remove("done");
    if (done) {
      setTimeout(() => {
        el.classList.add("done");
      }, idx * 55);
    }
  });
}

function updateGauge(riskScore, verdictLevel) {
  const arc = document.getElementById("gauge-arc");
  const circumference = 301.59;
  const pct = Math.max(0, Math.min(100, Number(riskScore) || 0));
  const offset = circumference - (pct / 100) * circumference;
  const colorMap = {
    critical: "#ef4444",
    high: "#fb923c",
    medium: "#f59e0b",
    low: "#22c55e",
  };
  arc.style.strokeDashoffset = String(offset);
  arc.style.stroke = colorMap[verdictLevel] || "#38bdf8";
  setText("score-circle", `${pct}%`);
}

function renderHighlightedMaskedText(maskedText, spans) {
  const container = document.getElementById("masked-text-view");
  container.replaceChildren();
  if (!maskedText) {
    const empty = document.createElement("span");
    empty.className = "muted";
    empty.textContent = "No message text supplied (URL-only inspection).";
    container.appendChild(empty);
    return;
  }

  let cursor = 0;
  const sorted = [...(spans || [])].sort((a, b) => a.start - b.start);
  for (const sp of sorted) {
    if (sp.start > cursor) {
      container.appendChild(document.createTextNode(maskedText.slice(cursor, sp.start)));
    }
    const mark = document.createElement("span");
    mark.className = "span-coercion";
    mark.title = `${sp.label}: ${sp.explanation}`;
    mark.textContent = maskedText.slice(sp.start, sp.end);
    container.appendChild(mark);
    cursor = Math.max(cursor, sp.end);
  }
  if (cursor < maskedText.length) {
    container.appendChild(document.createTextNode(maskedText.slice(cursor)));
  }
}

function renderHomoglyphHost(decodedHost, hits) {
  const line = document.createElement("div");
  line.className = "homoglyph-diff";
  const byIdx = new Map();
  for (const hit of hits || []) {
    byIdx.set(hit.index, hit);
  }
  for (let i = 0; i < decodedHost.length; i += 1) {
    const ch = decodedHost[i];
    const hit = byIdx.get(i);
    if (hit) {
      const bad = document.createElement("span");
      bad.className = "hg-bad";
      bad.title = `${hit.script_name} (${hit.codepoint}) impersonates '${hit.looks_like}'`;
      bad.textContent = `${ch}[${hit.codepoint}]`;
      line.appendChild(bad);
    } else {
      line.appendChild(document.createTextNode(ch));
    }
  }
  return line;
}

function renderDomainComparator(urls) {
  const section = document.getElementById("comparator-section");
  const grid = document.getElementById("comparator-grid");
  grid.replaceChildren();

  const targetUrl = (urls || []).find((u) => (u.homoglyph_hits && u.homoglyph_hits.length > 0) || u.typosquat_match);
  if (!targetUrl) {
    section.classList.add("hidden");
    return;
  }

  section.classList.remove("hidden");
  const fakeBox = document.createElement("div");
  fakeBox.className = "comp-box comp-bad";
  const fakeLbl = document.createElement("div");
  fakeLbl.className = "comp-label";
  fakeLbl.textContent = "Suspicious Lookalike Link";
  fakeBox.appendChild(fakeLbl);
  fakeBox.appendChild(renderHomoglyphHost(targetUrl.decoded_host || targetUrl.host, targetUrl.homoglyph_hits));
  const fakeSub = document.createElement("div");
  fakeSub.className = "muted";
  fakeSub.textContent = targetUrl.homoglyph_hits && targetUrl.homoglyph_hits.length
    ? `Contains ${targetUrl.homoglyph_hits.length} non-ASCII lookalike character(s).`
    : `Suspicious domain variation (${targetUrl.typosquat_match.kind.replace(/_/g, " ")}).`;
  fakeBox.appendChild(fakeSub);

  const realBox = document.createElement("div");
  realBox.className = "comp-box comp-good";
  const realLbl = document.createElement("div");
  realLbl.className = "comp-label";
  realLbl.textContent = "Official Protected Domain";
  const realDom = document.createElement("div");
  realDom.className = "comp-domain";
  realDom.textContent = (targetUrl.typosquat_match && targetUrl.typosquat_match.brand_domain) || targetUrl.ascii_skeleton_host;
  const realSub = document.createElement("div");
  realSub.className = "muted";
  realSub.textContent = "Type or bookmark this official ASCII domain directly in a new tab.";
  realBox.appendChild(realLbl);
  realBox.appendChild(realDom);
  realBox.appendChild(realSub);

  grid.appendChild(fakeBox);
  grid.appendChild(realBox);
}

function renderBaselineComparison(comp, verdictLevel) {
  const grid = document.getElementById("baseline-grid");
  grid.replaceChildren();
  if (!comp) {
    return;
  }
  const isThreat = verdictLevel !== "low";

  const cards = [];
  if (comp.legacy_keywords_pct !== null && comp.legacy_keywords_pct !== undefined) {
    const kwPct = comp.legacy_keywords_pct;
    const kwTag = isThreat && kwPct < 45 ? ["FOOLED (Missed!)", "tag-fooled"] : (!isThreat && kwPct >= 45 ? ["False Alarm", "tag-fooled"] : ["Matched", "tag-neutral"]);
    cards.push({ title: "Legacy Keyword Filter", score: `${kwPct}%`, tag: kwTag[0], cls: kwTag[1], winner: false });
  }
  if (comp.naive_raw_url_pct !== null && comp.naive_raw_url_pct !== undefined) {
    const nvPct = comp.naive_raw_url_pct;
    const nvTag = !isThreat && nvPct >= 50 ? ["FALSE ALARM (Path Bias!)", "tag-fooled"] : (isThreat && nvPct < 50 ? ["FOOLED (Missed!)", "tag-fooled"] : ["Flagged", "tag-neutral"]);
    cards.push({ title: "Naive Raw-URL ML", score: `${nvPct}%`, tag: nvTag[0], cls: nvTag[1], winner: false });
  }
  cards.push({
    title: "ShieldLocal Hybrid",
    score: `${comp.shieldlocal_pct}%`,
    tag: isThreat ? "Threat Caught" : "Verified Low Risk",
    cls: "tag-caught",
    winner: true,
  });

  for (const c of cards) {
    const div = document.createElement("div");
    div.className = c.winner ? "baseline-card winner" : "baseline-card";
    const t = document.createElement("div");
    t.className = "baseline-title";
    t.textContent = c.title;
    const s = document.createElement("div");
    s.className = "baseline-score";
    s.textContent = c.score;
    const tag = document.createElement("span");
    tag.className = `baseline-tag ${c.cls}`;
    tag.textContent = c.tag;
    div.appendChild(t);
    div.appendChild(s);
    div.appendChild(tag);
    grid.appendChild(div);
  }
}

function renderEmailForensics(emailRes) {
  const section = document.getElementById("email-section");
  const wrap = document.getElementById("email-details");
  wrap.replaceChildren();
  if (!emailRes || !emailRes.detected_headers) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");
  const hdr = emailRes.headers || {};
  const meta = document.createElement("p");
  meta.className = "muted";
  meta.textContent = `From: ${hdr.from || "—"} | Reply-To: ${hdr.reply_to || "—"} | Return-Path: ${hdr.return_path || "—"}`;
  wrap.appendChild(meta);

  const flags = emailRes.flags || [];
  if (flags.length > 0) {
    const ul = document.createElement("ul");
    ul.className = "clean-list";
    for (const fl of flags) {
      const li = document.createElement("li");
      li.textContent = `[${fl.severity.toUpperCase()}] ${fl.label}: ${fl.detail}`;
      ul.appendChild(li);
    }
    wrap.appendChild(ul);
  } else {
    const ok = document.createElement("p");
    ok.className = "muted";
    ok.textContent = "Email headers did not show Reply-To mismatch or explicit SPF/DKIM failures.";
    wrap.appendChild(ok);
  }
}

function renderUrlForensics(urls) {
  const wrap = document.getElementById("url-forensics-list");
  wrap.replaceChildren();
  if (!urls || urls.length === 0) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No URLs found in input.";
    wrap.appendChild(p);
    return;
  }

  for (const u of urls) {
    const card = document.createElement("div");
    card.className = "url-card";

    const header = document.createElement("div");
    header.style.fontWeight = "700";
    header.textContent = `Host: ${u.decoded_host || u.raw_url} (Combined URL Risk: ${Math.round(u.url_combined_risk * 100)}%)`;
    card.appendChild(header);

    if (u.homoglyph_hits && u.homoglyph_hits.length > 0) {
      const lbl = document.createElement("div");
      lbl.className = "muted";
      lbl.textContent = `Homoglyph Character Diff (looks like ASCII '${u.ascii_skeleton_host}'):`;
      card.appendChild(lbl);
      card.appendChild(renderHomoglyphHost(u.decoded_host, u.homoglyph_hits));
    }

    if (u.flags && u.flags.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "clean-list";
      for (const fl of u.flags) {
        const li = document.createElement("li");
        li.textContent = `[${fl.severity.toUpperCase()}] ${fl.label}: ${fl.detail}`;
        ul.appendChild(li);
      }
      card.appendChild(ul);
    } else {
      const ok = document.createElement("div");
      ok.className = "muted";
      ok.textContent = "No static URL anomalies or homoglyphs detected.";
      card.appendChild(ok);
    }
    wrap.appendChild(card);
  }
}

function setChannelBar(barId, valId, pct) {
  const bar = document.getElementById(barId);
  const val = document.getElementById(valId);
  const clamped = Math.max(0, Math.min(100, pct || 0));
  bar.style.width = `${clamped}%`;
  bar.style.background = clamped >= 70 ? "#ef4444" : clamped >= 40 ? "#f59e0b" : "#38bdf8";
  val.textContent = `${clamped}%`;
}

function pushHistory(data) {
  const firstDefanged = data.urls && data.urls[0] ? data.urls[0].defanged_url : "";
  const previewText = (data.pii_redaction.masked_text || "").slice(0, 64);
  const label = firstDefanged || previewText || "Inspection";
  sessionHistory.unshift({ label, data });
  if (sessionHistory.length > 8) {
    sessionHistory.pop();
  }
  const wrap = document.getElementById("history-list");
  wrap.replaceChildren();
  for (const item of sessionHistory) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    const left = document.createElement("span");
    left.className = "history-title";
    left.textContent = item.label;
    const right = document.createElement("span");
    right.className = "pill";
    right.textContent = `${item.data.risk_score}%`;
    btn.appendChild(left);
    btn.appendChild(right);
    btn.addEventListener("click", () => renderResult(item.data, false));
    wrap.appendChild(btn);
  }
}

function renderResult(data, recordHistory = true) {
  lastRenderedResult = data;
  emptyState.classList.add("hidden");
  resultContent.classList.remove("hidden");
  setPipelineDone(true);

  const verdictBox = document.getElementById("verdict-box");
  verdictBox.className = `verdict-box verdict-${data.verdict_level}`;
  setText("verdict-label", data.verdict);
  setText("playbook-headline", data.playbook.headline);
  setText("confidence-pill", `Confidence: ${data.confidence}`);
  if (data.elapsed_ms !== undefined) {
    setText("latency-pill", `${data.elapsed_ms} ms`);
  }
  updateGauge(data.risk_score, data.verdict_level);

  const defangRow = document.getElementById("defanged-row");
  if (data.urls && data.urls.length > 0 && data.urls[0].defanged_url) {
    defangRow.classList.remove("hidden");
    setText("defanged-url-text", data.urls[0].defanged_url);
  } else {
    defangRow.classList.add("hidden");
  }

  setChannelBar("bar-url-ml", "val-url-ml", data.channels.url_ml);
  setChannelBar("bar-url-forensic", "val-url-forensic", data.channels.url_forensics);
  setChannelBar("bar-text-ml", "val-text-ml", data.channels.text_ml);
  setChannelBar("bar-coercion", "val-coercion", data.channels.coercion_taxonomy);

  renderBaselineComparison(data.baseline_comparison, data.verdict_level);
  renderDomainComparator(data.urls);
  renderEmailForensics(data.email_forensics);

  const pii = data.pii_redaction;
  if (pii.total_redacted > 0) {
    const parts = Object.entries(pii.counts).map(([k, v]) => `${v} ${k}`);
    setText("pii-summary", `Masked ${pii.total_redacted} personal item(s) locally before inspection: ${parts.join(", ")}.`);
  } else {
    setText("pii-summary", "No personal identifiers detected; processed 100% locally.");
  }
  renderHighlightedMaskedText(pii.masked_text, data.coercion.spans);
  renderUrlForensics(data.urls);

  const reasonList = document.getElementById("coercion-reasons");
  reasonList.replaceChildren();
  const spans = data.coercion.spans || [];
  if (spans.length === 0) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No coercion or extortion patterns flagged in message phrasing.";
    reasonList.appendChild(li);
  } else {
    for (const sp of spans) {
      const li = document.createElement("li");
      li.textContent = `${sp.label} ("${sp.matched_text}"): ${sp.explanation}`;
      reasonList.appendChild(li);
    }
  }

  const chipWrap = document.getElementById("token-chips");
  chipWrap.replaceChildren();
  const textTokens = (data.text_explanations && data.text_explanations.top_tokens) || [];
  for (const tok of textTokens) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `text: "${tok.token}" (+${tok.impact})`;
    chipWrap.appendChild(chip);
  }
  for (const u of data.urls || []) {
    for (const tok of (u.top_tokens || []).slice(0, 3)) {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = `url ngram: "${tok.token}" (+${tok.impact})`;
      chipWrap.appendChild(chip);
    }
  }

  const actionList = document.getElementById("action-list");
  actionList.replaceChildren();
  for (const act of data.playbook.actions || []) {
    const li = document.createElement("li");
    li.textContent = act;
    actionList.appendChild(li);
  }
  setText("guardrail-note", data.playbook.guardrail);

  const llmNote = document.getElementById("local-llm-note");
  if (data.local_llm && data.local_llm.explanation) {
    llmNote.textContent = `Local LLM Coach: ${data.local_llm.explanation}`;
    llmNote.classList.remove("hidden");
  } else {
    llmNote.classList.add("hidden");
  }

  if (recordHistory) {
    pushHistory(data);
  }
}

async function runAnalysis() {
  clearError();
  const text = textInput.value.trim();
  const url = urlInput.value.trim();
  if (!text && !url) {
    showError("Enter a URL, a suspicious message, or load a .eml file.");
    return;
  }

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Inspecting...";
  setPipelineDone(false);
  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-ShieldLocal-Client": "dashboard",
      },
      body: JSON.stringify({
        text,
        url,
        use_local_llm: Boolean(localLlmToggle.checked),
      }),
    });
    const payload = await resp.json();
    if (!resp.ok) {
      showError(payload.error || "Analysis failed.");
      return;
    }
    renderResult(payload, true);
  } catch (_err) {
    showError("Could not reach the local ShieldLocal server on 127.0.0.1.");
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Inspect Offline";
  }
}

async function loadInitialData() {
  try {
    const hResp = await fetch("/api/health");
    const health = await hResp.json();
    setText("model-pill", health.model_loaded ? "ML + Forensics Ready" : "Forensics Mode (No Model)");
  } catch (_e) {
    setText("model-pill", "Server Offline");
  }

  try {
    const sResp = await fetch("/api/samples");
    const samples = await sResp.json();
    for (const sc of samples.scenarios || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.textContent = sc.title;
      btn.addEventListener("click", () => {
        urlInput.value = sc.url || "";
        textInput.value = sc.text || "";
        runAnalysis();
      });
      sampleStrip.appendChild(btn);
    }
  } catch (_e) {
    // Non-fatal
  }

  try {
    const bResp = await fetch("/api/benchmarks");
    if (bResp.ok) {
      const bench = await bResp.json();
      renderBenchmarks(bench);
    }
  } catch (_e) {
    // Non-fatal
  }
}

function renderBenchmarks(bench) {
  const kpiRow = document.getElementById("benchmark-kpis");
  kpiRow.replaceChildren();
  const kpis = [
    { val: `${bench.url_ablation.debiased_ml_heldout_test.roc_auc}`, lbl: "De-Biased HTTPS URL ROC-AUC" },
    { val: `${bench.url_ablation.hybrid_url_stress.fpr}%`, lbl: "Legitimate Deep-Link False Positive Rate" },
    { val: `${bench.text_ablation.hybrid_stress.f1}%`, lbl: "AI-Polished Scam Detection F1" },
    { val: `${bench.end_to_end_stress.accuracy}%`, lbl: "End-to-End Stress Suite Accuracy" },
    { val: `${bench.avg_inference_latency_ms} ms`, lbl: "Avg On-Device Inference Latency" },
  ];
  for (const k of kpis) {
    const card = document.createElement("div");
    card.className = "kpi-card";
    const v = document.createElement("div");
    v.className = "kpi-val";
    v.textContent = k.val;
    const l = document.createElement("div");
    l.className = "kpi-lbl";
    l.textContent = k.lbl;
    card.appendChild(v);
    card.appendChild(l);
    kpiRow.appendChild(card);
  }

  const b = bench.dataset_summary.uci_phiusiil_bias;
  setText(
    "bias-narrative",
    `Audit of ${bench.dataset_summary.uci_phiusiil_total.toLocaleString()} UCI PhiUSIIL URLs revealed ${b.raw_legit_http_pct}% of legitimate rows used HTTP and ${b.raw_legit_with_path_pct}% had URL paths—causing a naive full-URL classifier to suffer a ${bench.url_ablation.naive_raw_ml_stress.fpr}% false-positive rate on real .gov/.edu deep links, cut to ${bench.url_ablation.hybrid_url_stress.fpr}% by ShieldLocal de-biasing.`
  );

  const tbody = document.getElementById("competitor-tbody");
  tbody.replaceChildren();
  for (const row of bench.competitor_matrix || []) {
    const tr = document.createElement("tr");
    if (String(row.tool).startsWith("ShieldLocal")) {
      tr.className = "row-highlight";
    }
    const cols = [
      row.tool,
      row.on_device_privacy,
      row.zero_link_fetch,
      row.homoglyph_diff,
      row.youth_scam_calibration,
      row.latency,
    ];
    for (const val of cols) {
      const td = document.createElement("td");
      td.textContent = String(val);
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  const stressBody = document.getElementById("stress-tbody");
  stressBody.replaceChildren();
  for (const item of bench.stress_case_details || []) {
    const tr = document.createElement("tr");
    const vals = [
      item.id,
      String(item.category).replace(/_/g, " "),
      item.actual_label === 1 ? "Threat" : "Safe",
      `${item.risk_score}%`,
      item.verdict,
    ];
    for (const v of vals) {
      const td = document.createElement("td");
      td.textContent = v;
      tr.appendChild(td);
    }
    stressBody.appendChild(tr);
  }
}

function initModalAndExtras() {
  const modal = document.getElementById("chart-modal");
  const modalImg = document.getElementById("modal-img");
  const modalTitle = document.getElementById("modal-title");
  const closeModal = () => modal.classList.add("hidden");

  document.querySelectorAll(".zoomable-chart").forEach((img) => {
    img.addEventListener("click", () => {
      modalImg.src = img.getAttribute("src");
      modalTitle.textContent = img.getAttribute("alt") || "Chart";
      modal.classList.remove("hidden");
    });
  });

  document.getElementById("modal-close-btn").addEventListener("click", closeModal);
  document.getElementById("modal-backdrop").addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeModal();
    }
  });

  emlFileInput.addEventListener("change", () => {
    clearError();
    const file = emlFileInput.files && emlFileInput.files[0];
    if (!file) {
      return;
    }
    if (!/\.(eml|txt)$/i.test(file.name)) {
      showError("Only .eml or .txt files are supported.");
      return;
    }
    if (file.size > 512 * 1024) {
      showError("Email file exceeds 512 KB local inspection limit.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      urlInput.value = "";
      textInput.value = String(reader.result || "").slice(0, 16000);
      runAnalysis();
    };
    reader.readAsText(file);
  });

  copyReportBtn.addEventListener("click", async () => {
    if (!lastRenderedResult) {
      return;
    }
    const urls = (lastRenderedResult.urls || []).map((u) => u.defanged_url).join(", ") || "None";
    const summary = [
      `ShieldLocal Redacted Safety Report`,
      `Verdict: ${lastRenderedResult.verdict} (${lastRenderedResult.risk_score}% risk, ${lastRenderedResult.confidence} confidence)`,
      `Defanged URL(s): ${urls}`,
      `Guidance: ${lastRenderedResult.playbook.headline}`,
      `Redacted Text: ${lastRenderedResult.pii_redaction.masked_text || "N/A"}`,
    ].join("\n");
    try {
      await navigator.clipboard.writeText(summary);
      copyReportBtn.textContent = "Copied!";
      setTimeout(() => {
        copyReportBtn.textContent = "Copy Safe Summary";
      }, 1500);
    } catch (_e) {
      copyReportBtn.textContent = "Clipboard Unavailable";
    }
  });
}

analyzeForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runAnalysis();
});

clearBtn.addEventListener("click", () => {
  urlInput.value = "";
  textInput.value = "";
  clearError();
  setPipelineDone(false);
  resultContent.classList.add("hidden");
  emptyState.classList.remove("hidden");
});

initTabs();
initModalAndExtras();
loadInitialData();
