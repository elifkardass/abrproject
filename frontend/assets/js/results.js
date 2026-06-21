/* ============================================================================
 * Wave V results page — reads summary.json live and renders it with Chart.js.
 * The latest run is found automatically from the http.server directory listing.
 * ==========================================================================*/

const charts = {};

document.addEventListener("DOMContentLoaded", () => {
  const sel = document.getElementById("modelSelect");
  CONFIG.MODELS.forEach((m) => {
    const o = document.createElement("option");
    o.value = m;
    o.textContent = "Model " + m.slice(0, 2).replace(/^0/, "");
    if (m === CONFIG.DEFAULT_MODEL) o.selected = true;
    sel.appendChild(o);
  });
  sel.addEventListener("change", () => loadModel(sel.value));
  loadModel(CONFIG.DEFAULT_MODEL);
  loadSampleAnalyses();
});

// Per-sample test analyses (latency scatter + feature importance), from the CSV.
async function loadSampleAnalyses() {
  try {
    await DataStore.load();
    const rows = [];
    for (const ear of DataStore.earsById.values()) rows.push(...ear.records);
    renderLatencyScatter(rows);
    renderFeatureImportance(rows);
  } catch (e) {
    console.error(e);
    const note = document.getElementById("latNote");
    if (note) note.textContent = "Could not load per-sample test data.";
  }
}

async function loadModel(model) {
  toggle("loading");
  try {
    const dir = `${CONFIG.RESULTS_ROOT}/${model}`;
    const runs = await listRuns(dir); // newest to oldest

    if (runs.length === 0) throw new Error(`No run found for this model: ${model}`);

    // Find the latest run that HAS a summary.json (skip empty/partial run folders)
    let summary = null, used = null;
    for (const run of runs) {
      try {
        summary = await fetchJSON(`${dir}/${run}/summary.json`);
        used = run;
        break;
      } catch (_) { /* no summary in this run, try the previous one */ }
    }
    if (!summary) throw new Error(`No summary.json found for ${model}`);

    document.getElementById("runMeta").textContent =
      `Run: ${used}  ·  ${summary.epochs} epochs  ·  device: ${summary.device || "—"}`;
    render(summary);
    toggle("body");
  } catch (e) {
    console.error(e);
    document.getElementById("errMsg").innerHTML =
      `${e.message}<br><small>Start the server from the repo root: <code>python3 -m http.server 8000</code></small>`;
    toggle("error");
  }
}

// Parses the http.server HTML directory listing and returns run folders, newest first.
async function listRuns(dir) {
  const res = await fetch(dir + "/");
  if (!res.ok) throw new Error(`Could not read directory: ${dir}`);
  const html = await res.text();
  const doc = new DOMParser().parseFromString(html, "text/html");
  const runs = [...doc.querySelectorAll("a")]
    .map((a) => a.getAttribute("href").replace(/\/$/, "").split("/").pop())
    .filter((h) => /^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$/.test(h));
  runs.sort().reverse(); // newest first
  return runs;
}

async function fetchJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not read: ${url}`);
  return res.json();
}

function toggle(which) {
  document.getElementById("resultsLoading").classList.toggle("d-none", which !== "loading");
  document.getElementById("resultsBody").classList.toggle("d-none", which !== "body");
  document.getElementById("resultsError").classList.toggle("d-none", which !== "error");
}

/* ------------------------------ Render ------------------------------------*/
function render(s) {
  const m = s.test_metrics || {};
  renderMetrics(m);
  renderConfusion(m);
  renderBinMae(m.per_bin_mae || {});
  renderCurves(s.history || []);
}

function renderMetrics(m) {
  // Two headline metrics: classification (balanced accuracy) + regression (latency MAE)
  const balAcc = m.balanced_accuracy != null ? m.balanced_accuracy : m.accuracy;
  const balLabel = m.balanced_accuracy != null ? "Balanced Accuracy" : "Accuracy";
  const hero = [
    { label: `${balLabel} (Wave V detection)`, value: pct(balAcc), cls: "good", sub: "mean of recall + specificity" },
    { label: "Latency MAE (Wave V time)", value: `${fix(m.latency_mae, 3)} ms`, cls: "brand", sub: `R² ${fix(m.latency_r2, 3)} · mean absolute error` },
  ];
  document.getElementById("heroMetrics").innerHTML = hero
    .map(
      (h) =>
        `<div class="hero-metric"><div class="label">${h.label}</div><div class="value ${h.cls}">${h.value}</div><div class="sub">${h.sub}</div></div>`
    )
    .join("");

  // Remaining metrics: a compact divided strip, not cards
  const strip = [
    ["Accuracy", pct(m.accuracy)],
    ["Precision", pct(m.precision)],
    ["Recall", pct(m.recall)],
    ["Specificity", pct(m.specificity)],
    ["F1", fix(m.f1, 3)],
    ["Latency R²", fix(m.latency_r2, 3)],
  ];
  document.getElementById("statStrip").innerHTML = strip
    .map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`)
    .join("");
}

function renderConfusion(m) {
  const { tp = 0, tn = 0, fp = 0, fn = 0 } = m;
  document.getElementById("confusion").innerHTML = `
    <table class="cm-table">
      <tr><td class="cm-head"></td><td class="cm-head">Pred: Present</td><td class="cm-head">Pred: Absent</td></tr>
      <tr><td class="cm-head">Actual: Present</td><td class="cm-tp"><span class="big">${tp}</span>TP</td><td class="cm-fn"><span class="big">${fn}</span>FN</td></tr>
      <tr><td class="cm-head">Actual: Absent</td><td class="cm-fp"><span class="big">${fp}</span>FP</td><td class="cm-tn"><span class="big">${tn}</span>TN</td></tr>
    </table>`;
}

function renderBinMae(perBin) {
  const order = ["lt6", "6_7", "7_8", "8_9", "9_10", "ge10"];
  const labels = order.filter((k) => k in perBin);
  const vals = labels.map((k) => perBin[k]);
  draw("binMaeChart", {
    type: "bar",
    data: {
      labels: labels.map(prettyBin),
      datasets: [{ label: "MAE (ms)", data: vals, backgroundColor: "#5c7cfa", borderRadius: 6 }],
    },
    options: baseOpts({ y: "MAE (ms)" }),
  });
}

function renderCurves(history) {
  const ep = history.map((h) => h.epoch);
  const trLoss = history.map((h) => h.train?.total_loss);
  const vaLoss = history.map((h) => h.val?.total_loss);
  const vaAcc = history.map((h) => h.val_threshold_eval?.balanced_accuracy);
  const vaMae = history.map((h) => h.val_threshold_eval?.latency_mae);

  draw("lossChart", {
    type: "line",
    data: {
      labels: ep,
      datasets: [
        line("Train Loss", trLoss, "#adb5bd"),
        line("Val Loss", vaLoss, "#3b5bdb"),
      ],
    },
    options: baseOpts({ x: "epoch", y: "loss", title: "Loss" }),
  });

  draw("accChart", {
    type: "line",
    data: {
      labels: ep,
      datasets: [
        line("Val Balanced Accuracy", vaAcc, "#2f9e44", "y"),
        line("Val Latency MAE", vaMae, "#e03131", "y1"),
      ],
    },
    options: {
      ...baseOpts({ x: "epoch" }),
      scales: {
        x: { title: { display: true, text: "epoch" }, grid: { color: CONFIG.COLOR.grid } },
        y: { position: "left", title: { display: true, text: "balanced accuracy" }, grid: { color: CONFIG.COLOR.grid } },
        y1: { position: "right", title: { display: true, text: "MAE (ms)" }, grid: { drawOnChartArea: false } },
      },
    },
  });
}

/* ----------------- Per-sample test analyses (from CSV) --------------------*/
function renderLatencyScatter(rows) {
  const pts = [];
  for (const r of rows) {
    if (!(r["wave5_exists"] === "1" || r["wave5_exists"] === 1)) continue;
    const t = Number(r["accurate fifth latency"]);
    const p = Number(r["pred_latency_raw"]);
    if (Number.isFinite(t) && Number.isFinite(p)) pts.push({ x: t, y: p });
  }
  if (pts.length === 0) return;
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const lo = Math.min(...xs, ...ys), hi = Math.max(...xs, ...ys);
  document.getElementById("latNote").textContent =
    `${pts.length} test recordings with a Wave V present.`;

  draw("latScatter", {
    type: "scatter",
    data: {
      datasets: [
        { type: "line", label: "Perfect agreement (y = x)", data: [{ x: lo, y: lo }, { x: hi, y: hi }], borderColor: "#adb5bd", borderDash: [6, 4], borderWidth: 1.5, pointRadius: 0, fill: false },
        { type: "scatter", label: "Recordings", data: pts, backgroundColor: "rgba(59,91,219,0.35)", borderColor: "#3b5bdb", borderWidth: 0.5, pointRadius: 2.4, pointHoverRadius: 4 },
      ],
    },
    options: {
      ...baseOpts(),
      plugins: {
        legend: { display: true, position: "bottom" },
        tooltip: { callbacks: { label: (i) => `clinician ${i.parsed.x.toFixed(2)} → predicted ${i.parsed.y.toFixed(2)} ms` } },
      },
      scales: {
        x: { title: { display: true, text: "clinician latency (ms)" }, grid: { color: CONFIG.COLOR.grid } },
        y: { title: { display: true, text: "predicted latency (ms)" }, grid: { color: CONFIG.COLOR.grid } },
      },
    },
  });
}

function renderFeatureImportance(rows) {
  // Time windows (ms) to derive signal features over.
  const WINDOWS = [
    [0, 5], [5, 7], [6, 8], [7, 9], [8, 10], [9, 12], [0, 15],
  ];
  // Derived features built live from the raw waveform, plus the 5 engineered CSV columns.
  // Each entry: { name, get(row, wave) } — `wave` is the row's waveform (computed once).
  const derived = [];
  for (const [a, b] of WINDOWS) {
    const w = `${a}–${b} ms`;
    derived.push({ name: `Peak-to-peak ${w}`, get: (_, wf) => windowPtp(wf, a, b) });
    derived.push({ name: `Max abs ${w}`, get: (_, wf) => windowMaxAbs(wf, a, b) });
    derived.push({ name: `RMS ${w}`, get: (_, wf) => windowRms(wf, a, b) });
    derived.push({ name: `Mean abs ${w}`, get: (_, wf) => windowMeanAbs(wf, a, b) });
    derived.push({ name: `AUC abs ${w}`, get: (_, wf) => windowAucAbs(wf, a, b) });
  }
  // A latency-like feature: time of the max |amplitude| within 5–10 ms.
  derived.push({ name: "Time of max 5–10 ms", get: (_, wf) => windowTimeOfMaxAbs(wf, 5, 10) });

  // The 5 existing engineered CSV columns (read straight from the row).
  const engineered = [
    ["rms_0_10", "RMS 0–10 ms (engineered)"],
    ["ptp_5_10", "Peak-to-peak 5–10 ms (engineered)"],
    ["maxabs_5_10", "Max abs 5–10 ms (engineered)"],
    ["meanabs_6_10", "Mean abs 6–10 ms (engineered)"],
    ["auc_abs_0_10", "AUC abs 0–10 ms (engineered)"],
  ].map(([col, name]) => ({ name, get: (row) => Number(row[col]) }));

  const feats = [...derived, ...engineered];

  const sigCols = DataStore.signalCols;
  const y = rows.map((r) => (r["wave5_exists"] === "1" || r["wave5_exists"] === 1 ? 1 : 0));

  // Accumulate per-feature paired arrays. Compute each row's waveform ONCE and reuse.
  const xsByFeat = feats.map(() => []);
  const ysByFeat = feats.map(() => []);
  rows.forEach((r, i) => {
    const wf = buildWaveform(r, sigCols);
    for (let f = 0; f < feats.length; f++) {
      const v = feats[f].get(r, wf);
      if (Number.isFinite(v)) { xsByFeat[f].push(v); ysByFeat[f].push(y[i]); }
    }
  });

  const imp = feats
    .map((f, idx) => ({ name: f.name, v: Math.abs(pearson(xsByFeat[idx], ysByFeat[idx])) }))
    .filter((d) => Number.isFinite(d.v))
    .sort((a, b) => b.v - a.v)
    .slice(0, 13); // top features (≥10), most discriminative first

  draw("featImp", {
    type: "bar",
    data: {
      labels: imp.map((i) => i.name),
      datasets: [{ label: "|correlation| with Wave V", data: imp.map((i) => i.v), backgroundColor: "#5c7cfa", borderRadius: 5 }],
    },
    options: {
      ...baseOpts({ x: "|correlation| with Wave V presence" }),
      indexAxis: "y",
      plugins: { legend: { display: false } },
      scales: {
        x: { beginAtZero: true, title: { display: true, text: "|correlation| with Wave V presence" }, grid: { color: CONFIG.COLOR.grid } },
        y: { grid: { display: false } },
      },
    },
  });
}

/* --- Windowed signal-feature helpers (computed from a row's waveform) -------
 * Each takes a {t,y} waveform and a [lo,hi] ms window and returns a scalar.
 * Samples with t in [lo, hi] are used; out-of-window or empty → NaN.            */
function windowSlice(wf, lo, hi) {
  const ys = [];
  for (let i = 0; i < wf.t.length; i++) {
    if (wf.t[i] >= lo && wf.t[i] <= hi) ys.push(wf.y[i]);
  }
  return ys;
}
function windowPtp(wf, lo, hi) {
  const ys = windowSlice(wf, lo, hi);
  if (!ys.length) return NaN;
  return Math.max(...ys) - Math.min(...ys);
}
function windowMaxAbs(wf, lo, hi) {
  const ys = windowSlice(wf, lo, hi);
  if (!ys.length) return NaN;
  return Math.max(...ys.map(Math.abs));
}
function windowRms(wf, lo, hi) {
  const ys = windowSlice(wf, lo, hi);
  if (!ys.length) return NaN;
  return Math.sqrt(mean(ys.map((v) => v * v)));
}
function windowMeanAbs(wf, lo, hi) {
  const ys = windowSlice(wf, lo, hi);
  if (!ys.length) return NaN;
  return mean(ys.map(Math.abs));
}
function windowAucAbs(wf, lo, hi) {
  // Trapezoidal area under |signal| across the window.
  const t = [], y = [];
  for (let i = 0; i < wf.t.length; i++) {
    if (wf.t[i] >= lo && wf.t[i] <= hi) { t.push(wf.t[i]); y.push(Math.abs(wf.y[i])); }
  }
  if (t.length < 2) return NaN;
  let area = 0;
  for (let i = 1; i < t.length; i++) area += (t[i] - t[i - 1]) * (y[i] + y[i - 1]) / 2;
  return area;
}
function windowTimeOfMaxAbs(wf, lo, hi) {
  let bestT = NaN, bestV = -Infinity;
  for (let i = 0; i < wf.t.length; i++) {
    if (wf.t[i] < lo || wf.t[i] > hi) continue;
    const a = Math.abs(wf.y[i]);
    if (a > bestV) { bestV = a; bestT = wf.t[i]; }
  }
  return bestT;
}

/* ------------------------------ helpers -----------------------------------*/
function draw(id, cfg) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(document.getElementById(id), cfg);
}
function line(label, data, color, yAxisID) {
  return { label, data, borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: 0, tension: 0.3, yAxisID };
}
function baseOpts({ x, y, title } = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: { legend: { display: true, position: "bottom" }, title: { display: !!title, text: title } },
    scales: {
      x: { title: { display: !!x, text: x }, grid: { color: CONFIG.COLOR.grid } },
      y: { title: { display: !!y, text: y }, grid: { color: CONFIG.COLOR.grid } },
    },
  };
}
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const fix = (v, n) => (v == null ? "—" : Number(v).toFixed(n));
const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
function pearson(xs, ys) {
  const n = xs.length;
  if (!n) return 0;
  const mx = mean(xs), my = mean(ys);
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx, dy = ys[i] - my;
    sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
  }
  return sxx && syy ? sxy / Math.sqrt(sxx * syy) : 0;
}
// Coefficient of determination of predictions vs. true values (matches the model-side compute_r2).
function rSquared(trueArr, predArr) {
  const n = trueArr.length;
  if (!n) return 0;
  const mt = mean(trueArr);
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < n; i++) {
    ssRes += (predArr[i] - trueArr[i]) ** 2;
    ssTot += (trueArr[i] - mt) ** 2;
  }
  return ssTot > 0 ? 1 - ssRes / ssTot : 0;
}
function prettyBin(k) {
  return { lt6: "<6", "6_7": "6–7", "7_8": "7–8", "8_9": "8–9", "9_10": "9–10", ge10: "≥10" }[k] || k;
}
