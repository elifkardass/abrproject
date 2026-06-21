/* ============================================================================
 * Analyzer page — search, patient card, dB accordion, predict/test.
 * ==========================================================================*/

const els = {};
let currentEar = null;
let currentThresholdTrace = null;
let renderedCharts = new Map(); // db -> chart (lazy, rendered when accordion opens)

document.addEventListener("DOMContentLoaded", init);

async function init() {
  cache();
  bind();
  try {
    await DataStore.load();
    show("empty");
    buildSampleHints();
  } catch (e) {
    console.error(e);
    els.loadingState.innerHTML =
      '<i class="bi bi-exclamation-triangle text-danger"></i><p>Failed to load data. Make sure the server was started from the repo root:<br><code>python3 -m http.server 8000</code></p>';
  }
}

function cache() {
  [
    "searchInput", "searchBtn", "sampleList", "loadingState", "emptyState",
    "noResultState", "patientPanel", "sampleChips", "pId", "pSex", "pBirth", "pProtocol",
    "pLoss", "earSwitch", "dbAccordion", "predictBtn", "thresholdBadge",
    "thrValue", "thrExperimental", "thresholdTracePanel", "traceList", "traceWhy",
  ].forEach((id) => (els[id] = document.getElementById(id)));
}

function bind() {
  els.searchBtn.addEventListener("click", doSearch);
  els.searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") doSearch();
  });
  els.predictBtn.addEventListener("click", onPredict);
}

function show(which) {
  els.loadingState.classList.toggle("d-none", which !== "loading");
  els.emptyState.classList.toggle("d-none", which !== "empty");
  els.noResultState.classList.toggle("d-none", which !== "none");
  els.patientPanel.classList.toggle("d-none", which !== "patient");
}

/* ----------------------------- Search -------------------------------------*/
function buildSampleHints() {
  const samples = DataStore.sampleEars(10);
  const sampleTitles = {
    "3347_Left": "Missing test level example",
  };
  els.sampleList.innerHTML = samples
    .map((e) => `<option value="${e.ear_id}">${e.ear_id} · ${e.records.length} levels</option>`)
    .join("");
  els.sampleChips.innerHTML =
    '<span class="chips-label">Sample patients:</span>' +
    samples
      .slice(0, 6)
      .map((e) => `<button class="chip" data-ear="${e.ear_id}" title="${sampleTitles[e.ear_id] || ""}">${e.ear_id}</button>`)
      .join("");
  els.sampleChips.querySelectorAll(".chip").forEach((b) =>
    b.addEventListener("click", () => {
      els.searchInput.value = b.dataset.ear;
      doSearch();
    })
  );
}

function doSearch() {
  const q = els.searchInput.value;
  const results = DataStore.search(q);
  if (results.length === 0) return show("none");

  // A patient may have more than one ear → navigate via the ear switch
  const exact = DataStore.getEar(q.trim());
  loadEar(exact || results[0], results);
}

/* ------------------------- Load patient -----------------------------------*/
function loadEar(ear, siblings = null) {
  currentEar = ear;
  show("patient");

  els.pId.textContent = `${ear.id}  ·  ${ear.ear_id}`;
  els.pSex.textContent = `${sexLabel(ear.sex)} / ${sideLabel(ear.side)}`;
  els.pBirth.textContent = birthLabel(ear);
  els.pProtocol.textContent = `${ear.protocol || "ABR"}  ·  ${ear.test_date || "—"}`;
  els.pLoss.textContent = lossLabel(ear);

  // Switch buttons for the same patient's other ears
  const ears = DataStore.patientIndex.get(String(ear.id));
  els.earSwitch.innerHTML = "";
  if (ears && ears.size > 1) {
    [...ears].sort().forEach((eid) => {
      const b = document.createElement("button");
      b.className = "ear-pill" + (eid === ear.ear_id ? " active" : "");
      b.textContent = sideLabel(DataStore.getEar(eid).side);
      b.addEventListener("click", () => loadEar(DataStore.getEar(eid)));
      els.earSwitch.appendChild(b);
    });
  }

  buildAccordion(ear);
  resetAI();
}

function buildAccordion(ear) {
  const levels = groupByIntensity(ear);
  els.dbAccordion.innerHTML = "";
  renderedCharts = new Map();

  levels.forEach((level, idx) => {
    const tpl = document.getElementById("dbItemTemplate").content.cloneNode(true);
    const item = tpl.querySelector(".accordion-item");
    const btn = tpl.querySelector(".accordion-button");
    const collapse = tpl.querySelector(".accordion-collapse");
    const collapseId = `db-${ear.ear_id}-${level.db}`.replace(/[^\w-]/g, "");

    btn.setAttribute("data-bs-target", "#" + collapseId);
    collapse.id = collapseId;
    collapse.setAttribute("data-bs-parent", "#dbAccordion");

    item.style.animationDelay = Math.min(idx * 45, 360) + "ms"; // stagger entrance

    const info = recordWaveInfo(level.representative);
    tpl.querySelector(".db-label").textContent = `${level.db} dB`;
    tpl.querySelector(".db-badges").innerHTML = badgesFor(info, level.records.length);

    // The chart is drawn the first time the accordion opens (performance)
    collapse.addEventListener("shown.bs.collapse", () => {
      if (renderedCharts.has(level.db)) return;
      const canvas = item.querySelector("canvas");
      const wf = buildWaveform(level.representative, DataStore.signalCols);
      renderABRChart(canvas, wf, { realV: info.realV, aiV: info.aiV });
      item.querySelector(".wave-readout").innerHTML = readoutFor(info);
      renderedCharts.set(level.db, true);
    });

    els.dbAccordion.appendChild(item);
  });
}

function badgesFor(info, count) {
  const parts = [];
  if (info.wave5Exists)
    parts.push('<span class="pill pill-ok"><i class="bi bi-check-circle"></i> Wave V present</span>');
  else parts.push('<span class="pill pill-no"><i class="bi bi-x-circle"></i> No Wave V</span>');
  if (count > 1) parts.push(`<span class="pill pill-muted">${count} recordings</span>`);
  return parts.join("");
}

function readoutFor(info) {
  const ai = info.aiV != null ? `${info.aiV.toFixed(2)} ms` : "—";
  const real = info.realV != null ? `${info.realV.toFixed(2)} ms` : "none";
  const prob = info.predProb != null ? `${(info.predProb * 100).toFixed(0)}%` : "—";
  return `
    <div class="readout-box ai"><span class="dot"></span>AI Wave V: <strong>${ai}</strong> <small>(Wave V confidence ${prob})</small></div>
    <div class="readout-box real"><span class="dot"></span>Clinician Wave V: <strong>${real}</strong></div>`;
}

/* ----------------------- Predict / Test -----------------------------------*/
function resetAI() {
  currentThresholdTrace = null;
  els.thresholdBadge.classList.add("d-none");
  els.thresholdBadge.classList.remove("in");
  els.thrExperimental.classList.add("d-none");
  els.thresholdTracePanel.classList.add("d-none");
  els.traceList.innerHTML = "";
  els.traceWhy.innerHTML = "";
}

function onPredict() {
  if (!currentEar) return;
  currentThresholdTrace = buildThresholdTrace(currentEar);
  const thr = currentThresholdTrace?.predictedThreshold ?? currentEar.predicted_threshold;
  els.thrValue.textContent = thr != null ? `${thr} dB` : "no estimate";
  els.thresholdBadge.classList.remove("d-none");
  void els.thresholdBadge.offsetWidth; // reflow → trigger the entrance animation
  els.thresholdBadge.classList.add("in");
  els.thrExperimental.classList.add("d-none");
  renderThresholdTrace(currentThresholdTrace);
}

/* ----------------------- Threshold trace ----------------------------------*/
const BAND_META = {
  diff_0_10: { label: "0–10 dB", lowerBound: 0 },
  diff_15_30: { label: "15–30 dB", lowerBound: 15 },
  diff_35_60: { label: "35–60 dB", lowerBound: 35 },
  diff_65_plus: { label: "65+ dB", lowerBound: 65 },
  diff_0_15: { label: "0–15 dB", lowerBound: 0 },
  diff_20_25: { label: "20–25 dB", lowerBound: 20 },
  diff_0_25: { label: "0–25 dB", lowerBound: 0 },
  diff_30_60: { label: "30–60 dB", lowerBound: 30 },
  below_threshold: { label: "Below threshold", lowerBound: 0 },
};

function buildThresholdTrace(ear) {
  const route = DataStore.getRoute(ear.ear_id);
  if (!route) return null;

  const steps = [];
  for (let i = 0; i < 6; i++) {
    const intensity = numOrNull(route[`step${i}_intensity_v5`]);
    const predBand = route[`step${i}_pred_band_v5`] || null;
    const uniqueId = route[`step${i}_unique_id_v5`] || null;
    if (intensity == null && !predBand && !uniqueId) continue;
    const record = findRecordForRouteStep(ear, uniqueId, intensity);
    steps.push({
      index: i,
      uniqueId,
      intensity,
      predBand,
      record,
      level: record ? makeLevelFromRecord(record) : { db: intensity, representative: null, records: [] },
    });
  }

  if (!steps.length) return null;

  const firstStep = steps[0];
  const finalStep = steps[steps.length - 1];
  const initialThreshold = numOrNull(route["pred_threshold_from_iter_v5"]) ?? ear.predicted_threshold;
  const predictedThreshold =
    numOrNull(route["confirmed_threshold_v5"]) ??
    initialThreshold ??
    ear.predicted_threshold;
  const finalExactDifference = numOrNull(route["pred_real_difference_exact_iter_v5"]);
  const finalBand = route["pred_difference_band_final_v5"] || finalStep.predBand;
  const usedLevels = dedupeLevels(steps.map((s) => s.level));
  const confirmationPath = parseConfirmationPath(route["confirmation_path_v5"]);

  return {
    route,
    steps,
    firstLevel: firstStep.level,
    firstRecord: firstStep.record,
    firstBand: route["pred_difference_band_start_v5"] || firstStep.predBand,
    nextLevel: steps[1]?.level || null,
    finalLevel: finalStep.level,
    finalRecord: finalStep.record,
    initialThreshold,
    predictedThreshold,
    finalExactDifference,
    finalBand,
    usedLevels,
    confirmationPath,
    confirmedThreshold: numOrNull(route["confirmed_threshold_v5"]),
    extraTestsUsed: numOrNull(route["extra_tests_used_v5"]),
    confirmationSuccess:
      route["confirmation_success_v5"] === "True" ||
      route["confirmation_success_v5"] === true ||
      route["confirmation_success_v5"] === "1" ||
      route["confirmation_success_v5"] === 1,
    confirmationFailed:
      route["confirmation_failed_v5"] === "True" ||
      route["confirmation_failed_v5"] === true ||
      route["confirmation_failed_v5"] === "1" ||
      route["confirmation_failed_v5"] === 1,
    lastConfirmedWave5: numOrNull(route["last_confirmed_wave5_v5"]),
    reusedUpperTest: route["reused_upper_test_v5"] === "True" || route["reused_upper_test_v5"] === true || route["reused_upper_test_v5"] === "1" || route["reused_upper_test_v5"] === 1,
    reusedUpperLevel: numOrNull(route["reused_upper_level_v5"]),
    confirmationUpperLevel: numOrNull(route["confirmation_upper_level_v5"]),
    confirmationUpperWave5: numOrNull(route["confirmation_upper_wave5_v5"]),
    confirmationUpperSuccess:
      route["confirmation_upper_success_v5"] === "True" ||
      route["confirmation_upper_success_v5"] === true ||
      route["confirmation_upper_success_v5"] === "1" ||
      route["confirmation_upper_success_v5"] === 1,
    confirmationLowerLevel: numOrNull(route["confirmation_lower_level_v5"]),
    confirmationLowerWave5: numOrNull(route["confirmation_lower_wave5_v5"]),
    confirmationLowerSuccess:
      route["confirmation_lower_success_v5"] === "True" ||
      route["confirmation_lower_success_v5"] === true ||
      route["confirmation_lower_success_v5"] === "1" ||
      route["confirmation_lower_success_v5"] === 1,
    reachedLowband: route["reached_lowband_v5"] === "True" || route["reached_lowband_v5"] === true || route["reached_lowband_v5"] === "1" || route["reached_lowband_v5"] === 1,
    fallbackUsed: route["fallback_used_v5"] === "True" || route["fallback_used_v5"] === true || route["fallback_used_v5"] === "1" || route["fallback_used_v5"] === 1,
  };
}

function renderThresholdTrace(trace) {
  if (!trace || trace.predictedThreshold == null) {
    els.thresholdTracePanel.classList.add("d-none");
    return;
  }

  const finalDiffLabel = trace.finalExactDifference != null ? `${trace.finalExactDifference} dB` : "—";
  const finalThresholdLabel = `${trace.predictedThreshold} dB`;
  const initialThresholdLabel = trace.initialThreshold != null ? `${trace.initialThreshold} dB` : "—";
  const decisionSteps = trace.steps.map((step, idx) => renderDecisionTraceStep(trace, step, idx));
  const exactStep = traceStep(
    "Initial threshold estimate",
    trace.reachedLowband ? initialThresholdLabel : "Not reached",
    trace.reachedLowband
      ? `At ${trace.finalLevel?.db ?? "—"} dB, the model entered the 0–25 dB band and predicted an exact difference of ${finalDiffLabel}. This produced the first threshold estimate: ${initialThresholdLabel}.`
      : "The route did not reach the low-band exact-difference stage."
  );
  const confirmationStep = (trace.confirmationPath.length || trace.confirmationUpperLevel != null)
    ? traceStep("Confirmation", confirmationSummaryLabel(trace), confirmationSummaryMeta(trace))
    : "";
  const finalStep = traceStep(
    "Final prediction",
    finalThresholdLabel,
    `Final threshold after confirmation. ${finalThresholdMeta(trace)}`
  );

  els.traceList.innerHTML = [
    ...decisionSteps,
    exactStep,
    confirmationStep,
    finalStep,
  ].filter(Boolean).join("");

  els.traceWhy.innerHTML = `
    <div class="trace-chip-row">
      <div class="trace-chip"><span>Used levels</span><strong>${trace.usedLevels.map((lv) => `${lv.db} dB`).join(" → ")}</strong></div>
      ${trace.initialThreshold != null ? `<div class="trace-chip"><span>Initial estimate</span><strong>${initialThresholdLabel}</strong></div>` : ""}
      <div class="trace-chip"><span>Final estimate</span><strong>${finalThresholdLabel}</strong></div>
      <div class="trace-chip"><span>Confirmation result</span><strong>${trace.confirmationSuccess ? "Success" : "Fail"}</strong></div>
      ${(trace.confirmationPath.length || trace.confirmationUpperLevel != null) ? `<div class="trace-chip"><span>Confirmation check</span><strong>${confirmationPathLabel(trace)}</strong></div>` : ""}
    </div>
  `;

  els.thresholdTracePanel.classList.remove("d-none");
}

function traceStep(label, value, meta) {
  return `
    <div class="trace-step">
      <div class="trace-step-label">${label}</div>
      <div class="trace-step-value">${value}</div>
      <div class="trace-step-meta">${meta}</div>
    </div>
  `;
}

function renderDecisionTraceStep(trace, step, idx) {
  const info = step.record ? recordWaveInfo(step.record) : null;
  const band = BAND_META[step.predBand]?.label || step.predBand || "—";
  const latency = info && info.aiV != null ? `${info.aiV.toFixed(2)} ms` : "—";
  const confidence = info && info.predProb != null ? `${(info.predProb * 100).toFixed(0)}%` : "—";
  const nextStep = trace.steps[idx + 1];
  const existenceText = !info ? "Wave V status unavailable" : (info.predExists ? "Wave V present" : "No Wave V");
  let noteText = "";
  if (nextStep) {
    noteText = `The model treated the threshold as being ${band} below ${step.intensity} dB, so the next test level was selected as ${nextStep.intensity} dB.`;
  } else if (trace.reachedLowband) {
    noteText = info && !info.predExists
      ? `Wave V was not found at ${step.intensity} dB. This level still entered the low-band exact-difference stage, and the model used it to produce the first threshold estimate.`
      : `This level entered the low-band exact-difference stage, and the model used it to produce the first threshold estimate.`;
  } else {
    noteText = `No additional route step was needed before confirmation.`;
  }
  if (info && !info.predExists) {
    if (nextStep) {
      noteText = `Wave V was not found at ${step.intensity} dB. The threshold was assumed to be above this level.${nextStep ? ` The next test was chosen at ${nextStep.intensity} dB.` : ""}`;
    }
  }
  const bulletList = `
    <ul class="trace-bullets">
      <li><strong>AI Wave V:</strong> ${existenceText}</li>
      <li><strong>AI latency:</strong> ${latency}</li>
      <li><strong>Wave V confidence:</strong> ${confidence}</li>
      <li><strong>Predicted difference band:</strong> ${band}</li>
      ${nextStep ? `<li><strong>Next selected dB:</strong> ${nextStep.intensity} dB</li>` : ""}
    </ul>
    ${noteText ? `<div class="trace-note-text">${noteText}</div>` : ""}
  `;
  return traceStep(
    `Test ${idx + 1}`,
    `${step.intensity} dB`,
    bulletList
  );
}

function recordSummary(record, explicitBand = null) {
  if (!record) return "saved route step has no matching waveform row in the patient CSV";
  const info = recordWaveInfo(record);
  const waveText = info.predExists ? "AI says Wave V is present" : "AI says no Wave V";
  const latency = info.aiV != null ? `${info.aiV.toFixed(2)} ms` : "—";
  const confidence = info.predProb != null ? `${(info.predProb * 100).toFixed(0)}%` : "—";
  const band = BAND_META[explicitBand || predictedBandFor(record)]?.label || explicitBand || predictedBandFor(record) || "—";
  return `${waveText}; latency ${latency}; Wave V confidence ${confidence}; band ${band}`;
}

function predictedBandFor(record) {
  return record["predicted_difference_band"] || record["pred_difference_band_start_v5"] || record["pred_difference_band_final_v5"] || record["pred_difference_band"] || null;
}

function predictedDifferenceFor(record) {
  return numOrNull(record["predicted_difference"]) ??
    numOrNull(record["pred_real_difference_exact_iter_v5"]) ??
    numOrNull(record["pred_real_difference_exact"]) ??
    null;
}

function predictedThresholdFor(record) {
  return numOrNull(record["predicted_threshold"]) ??
    numOrNull(record["pred_threshold_from_iter_v5"]) ??
    numOrNull(record["pred_threshold_from_difference"]) ??
    null;
}

function dedupeLevels(levels) {
  const seen = new Set();
  return levels.filter((lv) => {
    if (!lv) return false;
    const key = `${lv.db}:${lv.representative?.unique_id ?? ""}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function makeLevelFromRecord(record) {
  return {
    db: numOrNull(record["intensity"]),
    representative: record,
    records: [record],
  };
}

function findRecordForRouteStep(ear, uniqueId, intensity) {
  const uid = uniqueId != null && uniqueId !== "" ? String(uniqueId) : null;
  const rows = ear.records;
  if (uid) {
    const exact = rows.find((r) => String(r["unique_id"]) === uid);
    if (exact) return exact;
  }
  const target = numOrNull(intensity);
  if (target == null) return null;
  const sameIntensity = rows.filter((r) => numOrNull(r["intensity"]) === target);
  if (!sameIntensity.length) return null;
  return sameIntensity.sort((a, b) => {
    const aReal = (a["wave5_exists"] === "1" || a["wave5_exists"] === 1) ? 1 : 0;
    const bReal = (b["wave5_exists"] === "1" || b["wave5_exists"] === 1) ? 1 : 0;
    return bReal - aReal;
  })[0];
}

function firstStepDb(trace) {
  return trace.steps[0]?.intensity ?? trace.firstLevel?.db ?? "—";
}

function finalThresholdMeta(trace) {
  if (trace.confirmationUpperLevel != null) {
    return trace.confirmationSuccess
      ? "kept after both confirmation checks passed"
      : "kept even though at least one confirmation check failed";
  }
  if (trace.reachedLowband) return "computed from the saved low-band exact difference";
  return "computed from the saved iterative route output";
}

function parseConfirmationPath(raw) {
  if (!raw || raw === "[]" || raw === "nan") return [];
  try {
    const normalized = String(raw).replace(/'/g, '"');
    const parsed = JSON.parse(normalized);
    return Array.isArray(parsed) ? parsed.map((item) => ({
      level: numOrNull(item.level),
      wave5: numOrNull(item.wave5),
      source: item.source || "",
    })) : [];
  } catch (e) {
    console.warn("Failed to parse confirmation path", raw, e);
    return [];
  }
}

function confirmationSummaryLabel(trace) {
  return trace.confirmationSuccess ? "Success" : "Fail";
}

function confirmationSummaryMeta(trace) {
  if (trace.confirmationUpperLevel == null) return "No saved confirmation check was available.";
  const parts = [];
  const predicted = trace.initialThreshold ?? trace.predictedThreshold;
  if (trace.confirmationUpperLevel === predicted) {
    parts.push(`Upper check: ${predicted} dB was already tested. Wave V was ${trace.confirmationUpperWave5 === 1 ? "found" : "not found"} at this level.`);
  } else {
    parts.push(`Upper check: ${predicted} dB was not directly tested, so the nearest tested level above it was checked at ${trace.confirmationUpperLevel} dB. Wave V was ${trace.confirmationUpperWave5 === 1 ? "found" : "not found"} there.`);
  }

  if (trace.confirmationLowerLevel != null) {
    parts.push(`Lower check: the nearest tested level below ${predicted} dB was ${trace.confirmationLowerLevel} dB. Wave V was ${trace.confirmationLowerWave5 === 1 ? "found" : "not found"} there.`);
  } else {
    parts.push(`Lower check: there was no tested level below ${predicted} dB, so the lower check was accepted automatically.`);
  }

  parts.push(
    trace.confirmationSuccess
      ? `Both checks passed, so the confirmation result was marked as success. The final threshold stayed at ${trace.predictedThreshold} dB.`
      : `At least one check failed, so the confirmation result was marked as fail. The final threshold still stayed at ${trace.predictedThreshold} dB.`
  );
  return parts.join(" ");
}

function confirmationPathLabel(trace) {
  if (trace.confirmationUpperLevel == null) return "No check";
  const upper = `${trace.confirmationUpperLevel} dB ${trace.confirmationUpperWave5 === 1 ? "✓" : "✗"}`;
  if (trace.confirmationLowerLevel == null) return upper;
  const lower = `${trace.confirmationLowerLevel} dB ${trace.confirmationLowerWave5 === 1 ? "✓" : "✗"}`;
  return `${upper} / ${lower}`;
}

/* ----------------------------- Labels -------------------------------------*/
function sexLabel(s) {
  if (!s) return "—";
  const u = String(s).toUpperCase();
  if (u === "E" || u === "M") return "Male";
  if (u === "K" || u === "F") return "Female";
  return s;
}
function sideLabel(s) {
  if (!s) return "—";
  return /left/i.test(s) ? "Left" : /right/i.test(s) ? "Right" : s;
}
function lossLabel(ear) {
  const r = ear.loss_right, l = ear.loss_left;
  const v = /left/i.test(ear.side || "") ? l : r;
  return v && v.trim() ? v : "—";
}

// Birth date plus age at test time, if both dates can be parsed.
function birthLabel(ear) {
  const birth = ear.birth_date && ear.birth_date.trim() ? ear.birth_date.trim() : null;
  if (!birth) return "—";
  const age = ageAtTest(birth, ear.test_date);
  return age != null ? `${birth}  ·  age ${age}` : birth;
}

// Parses dates like "3.10.2012" / "08.09.2014" (d.m.yyyy) and returns age in years.
function ageAtTest(birth, test) {
  const pb = parseDate(birth);
  const pt = parseDate(test);
  if (!pb || !pt) return null;
  let age = pt.y - pb.y;
  if (pt.m < pb.m || (pt.m === pb.m && pt.d < pb.d)) age -= 1;
  return age >= 0 && age < 130 ? age : null;
}

// Handles ISO "yyyy-mm-dd" and "d.m.yyyy" / "d/m/yyyy" formats.
function parseDate(s) {
  if (!s) return null;
  const parts = String(s).trim().split(/[.\-/]/).map((x) => parseInt(x, 10));
  if (parts.length < 3 || parts.some((n) => Number.isNaN(n))) return null;
  // If the first token is a 4-digit year → ISO order (y, m, d); otherwise day-first.
  const [a, b, c] = parts;
  return a > 31 ? { y: a, m: b, d: c } : { d: a, m: b, y: c };
}
