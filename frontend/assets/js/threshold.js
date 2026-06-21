const charts = {};
const BAND_LABELS = {
  below_threshold: "Below threshold",
  diff_0_25: "0–25 dB",
  diff_30_60: "30–60 dB",
  diff_65_plus: "65+ dB",
};

document.addEventListener("DOMContentLoaded", init);

async function init() {
  try {
    const root = CONFIG.THRESHOLD_RESULTS_ROOT || `${CONFIG.BACKEND}/threshold_estimation/results/ver5`;
    const [summary, bandCM, errCounts, featureSummary] = await Promise.all([
      fetchJson(`${root}/summary.json`),
      fetchJson(`${root}/band_confusion_matrix.json`),
      fetchJson(`${root}/threshold_error_counts.json`),
      fetchJson(`${root}/feature_summary.json`),
    ]);

    render(summary, bandCM, errCounts, featureSummary);
    toggle("body");
  } catch (e) {
    console.error(e);
    document.getElementById("thErrMsg").innerHTML =
      `${e.message}<br><small>Start the server from the repo root: <code>python3 -m http.server 8000</code></small>`;
    toggle("error");
  }
}

async function fetchJson(path) {
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) throw new Error(`Could not load ${path}`);
  return res.json();
}

function toggle(which) {
  document.getElementById("thLoading").classList.toggle("d-none", which !== "loading");
  document.getElementById("thBody").classList.toggle("d-none", which !== "body");
  document.getElementById("thError").classList.toggle("d-none", which !== "error");
}

function render(summary, bandCM, errCounts, featureSummary) {
  const band = summary.band_stage;
  const exact = summary.exact_lowband_stage;
  const threshold = summary.threshold_stage;
  const thresholdErr = summary.threshold_error;

  document.getElementById("runMeta").textContent =
    `${threshold.rows} ears · ver5 pipeline · source: JSON summary`;

  renderMetrics(threshold, band, exact);
  renderTolerance(threshold);
  renderBandConfusion(bandCM, band.accuracy, band.rows);
  renderErrorTable(errCounts, threshold.rows);
  renderFeatureImportance(featureSummary);
}

function renderMetrics(threshold, band, exact) {
  const hero = [
    { label: "Within ±5 dB", value: pct(threshold.within_5db), cls: "good", sub: "final threshold agreement" },
    { label: "Threshold MAE", value: `${threshold.mae.toFixed(1)} dB`, cls: "brand", sub: "mean absolute error" },
  ];
  document.getElementById("heroMetrics").innerHTML = hero
    .map((h) => `<div class="hero-metric"><div class="label">${h.label}</div><div class="value ${h.cls}">${h.value}</div><div class="sub">${h.sub}</div></div>`)
    .join("");

  const strip = [
    ["Ears evaluated", String(threshold.rows)],
    ["Exact match", pct(threshold.exact_accuracy)],
    ["Within ±10 dB", pct(threshold.within_10db)],
    ["Band accuracy", pct(band.accuracy)],
    ["Exact low-band coverage", pct(exact.valid_prediction_coverage)],
    ["Avg. steps used", threshold.steps_used_mean.toFixed(2)],
  ];
  document.getElementById("statStrip").innerHTML = strip
    .map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`)
    .join("");
}

function renderTolerance(threshold) {
  const buckets = [
    ["Exact", 100 * threshold.exact_accuracy],
    ["±5 dB", 100 * threshold.within_5db],
    ["±10 dB", 100 * threshold.within_10db],
  ];

  draw("tolChart", {
    type: "bar",
    data: {
      labels: buckets.map((b) => b[0]),
      datasets: [{
        label: "% of ears",
        data: buckets.map((b) => b[1]),
        backgroundColor: ["#5c7cfa", "#7048e8", "#4263eb"],
        borderRadius: 6,
      }],
    },
    options: {
      ...baseOpts({ y: "% of ears" }),
      scales: {
        x: { grid: { color: CONFIG.COLOR.grid } },
        y: { min: 0, max: 100, title: { display: true, text: "% of ears" }, grid: { color: CONFIG.COLOR.grid } },
      },
    },
  });
}

function renderBandConfusion(bandCM, acc, total) {
  const labels = bandCM.labels;
  const matrix = bandCM.matrix;
  let html = '<table class="cm-table"><tr><td class="cm-head"></td>';
  html += `<td class="cm-head" colspan="${labels.length}">Predicted band</td></tr>`;
  html += '<tr><td class="cm-head"></td>' + labels.map((b) => `<td class="cm-head">${formatBandLabel(b)}</td>`).join("") + "</tr>";
  labels.forEach((rb, i) => {
    html += `<tr><td class="cm-head">${i === 0 ? "Actual&nbsp;" : ""}${formatBandLabel(rb)}</td>`;
    labels.forEach((_, j) => {
      const c = matrix[i][j];
      const cls = i === j ? "cm-tp" : c > 0 ? "cm-fp" : "cm-zero";
      html += `<td class="${cls}"><span class="big">${c}</span></td>`;
    });
    html += "</tr>";
  });
  html += "</table>";
  html += `<p class="run-meta mt-2">Band accuracy (diagonal / total): <strong>${pct(acc)}</strong> · ${total} route states</p>`;
  document.getElementById("bandCM").innerHTML = html;
}

function renderErrorTable(errCounts, n) {
  const rows = errCounts.counts || [];
  const maxCount = Math.max(...rows.map((r) => r.count), 1);
  let html = '<table class="dist-table"><thead><tr><th>Threshold error (dB)</th><th>Ears</th><th>Share</th><th></th></tr></thead><tbody>';
  for (const row of rows) {
    const share = n ? (100 * row.count) / n : 0;
    const w = (100 * row.count) / maxCount;
    const hl = row.threshold_error_db === 0 ? ' class="hl"' : "";
    html += `<tr${hl}><td>${row.threshold_error_db}</td><td>${row.count}</td><td>${share.toFixed(1)}%</td><td class="bar"><span style="width:${w}%"></span></td></tr>`;
  }
  html += "</tbody></table>";
  html += `<p class="run-meta mt-2">Common bins: -10 → <strong>${errCounts.counts_common["-10"]}</strong>, -5 → <strong>${errCounts.counts_common["-5"]}</strong>, 0 → <strong>${errCounts.counts_common["0"]}</strong>, +5 → <strong>${errCounts.counts_common["5"]}</strong>, +10 → <strong>${errCounts.counts_common["10"]}</strong>.</p>`;
  html += `<p class="run-meta">Underestimation ratio: <strong>${pct(errCounts.negative_ratio)}</strong> · Overestimation ratio: <strong>${pct(errCounts.positive_ratio)}</strong></p>`;
  document.getElementById("errTable").innerHTML = html;
}

function renderFeatureImportance(featureSummary) {
  const top = featureSummary.exact_top_features || [];
  draw("threshFeatImp", {
    type: "bar",
    data: {
      labels: top.map((i) => prettyFeatureName(i.feature)),
      datasets: [{
        label: "importance",
        data: top.map((i) => i.importance),
        backgroundColor: "#5c7cfa",
        borderRadius: 5,
      }],
    },
    options: {
      ...baseOpts(),
      indexAxis: "y",
      plugins: { legend: { display: false } },
      scales: {
        x: { beginAtZero: true, title: { display: true, text: "Feature importance" }, grid: { color: CONFIG.COLOR.grid } },
        y: { grid: { display: false } },
      },
    },
  });
}

function draw(id, cfg) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(document.getElementById(id), { type: cfg.type || "scatter", ...cfg });
}

function baseOpts({ x, y, title } = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: { legend: { display: false }, title: { display: !!title, text: title } },
    scales: {
      x: { title: { display: !!x, text: x }, grid: { color: CONFIG.COLOR.grid } },
      y: { title: { display: !!y, text: y }, grid: { color: CONFIG.COLOR.grid } },
    },
  };
}

function pct(v) {
  return `${(100 * v).toFixed(1)}%`;
}

function formatBandLabel(label) {
  return BAND_LABELS[label] || label;
}

function prettyFeatureName(name) {
  return name
    .replaceAll("_", " ")
    .replace("pred ", "AI ")
    .replace("auc abs", "AUC abs")
    .replace("ptp", "PTP")
    .replace("rms", "RMS");
}
