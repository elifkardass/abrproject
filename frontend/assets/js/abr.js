/* ============================================================================
 * ABR signal processing + Chart.js rendering
 * Same preprocessing as the model dataset.py: baseline removal + 0–15ms crop.
 * ==========================================================================*/

// Determines whether a CSV header is a signal (time-axis) column.
// Signal column names are numbers (e.g. "-1", "6.2"); meta columns are not.
function isSignalColumn(name) {
  if (name === null || name === undefined || name === "") return false;
  const v = Number(name);
  return Number.isFinite(v);
}

// Extracts the signal columns (with a sorted time axis) from all headers.
function extractSignalColumns(fields) {
  const cols = fields.filter(isSignalColumn);
  cols.sort((a, b) => Number(a) - Number(b));
  return cols;
}

/**
 * Builds a displayable ABR waveform from a row.
 * - removes baseline (mean of -1..0 ms)
 * - crops to the 0..15 ms window
 * @returns {{t:number[], y:number[]}}
 */
function buildWaveform(row, signalCols) {
  const t = [];
  const yRaw = [];
  for (const c of signalCols) {
    const time = Number(c);
    const val = Number(row[c]);
    if (!Number.isFinite(val)) continue;
    t.push(time);
    yRaw.push(val);
  }

  // baseline correction
  let baseSum = 0,
    baseN = 0;
  for (let i = 0; i < t.length; i++) {
    if (t[i] >= CONFIG.BASELINE_MIN && t[i] <= CONFIG.BASELINE_MAX) {
      baseSum += yRaw[i];
      baseN++;
    }
  }
  const baseline = baseN > 0 ? baseSum / baseN : 0;

  // crop to window
  const tt = [];
  const yy = [];
  for (let i = 0; i < t.length; i++) {
    if (t[i] >= CONFIG.TIME_MIN && t[i] <= CONFIG.TIME_MAX) {
      tt.push(t[i]);
      yy.push(yRaw[i] - baseline);
    }
  }
  return { t: tt, y: yy };
}

// Finds the waveform amplitude at a given latency (ms) via linear interpolation.
function amplitudeAt(waveform, latency) {
  const { t, y } = waveform;
  if (latency == null || !Number.isFinite(latency) || t.length === 0) return null;
  if (latency <= t[0]) return y[0];
  if (latency >= t[t.length - 1]) return y[y.length - 1];
  for (let i = 1; i < t.length; i++) {
    if (t[i] >= latency) {
      const f = (latency - t[i - 1]) / (t[i] - t[i - 1]);
      return y[i - 1] + f * (y[i] - y[i - 1]);
    }
  }
  return null;
}

// Rounded-rectangle helper (for the label background).
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// Chart.js plugin that draws the vertical Wave V marker lines and their labels.
const waveMarkerPlugin = {
  id: "waveMarkers",
  afterDatasetsDraw(chart, args, opts) {
    const markers = chart.config.options.plugins.waveMarkers?.markers || [];
    const { ctx, chartArea, scales } = chart;
    markers.forEach((m) => {
      if (m.x == null || !Number.isFinite(m.x)) return;
      const px = scales.x.getPixelForValue(m.x);
      if (px < chartArea.left || px > chartArea.right) return;

      // Labels on two separate rows (avoids overlap when markers are close)
      const rowY = chartArea.top + (m.row || 0) * 16;
      const lineTop = chartArea.top + 34; // start below the two label rows

      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = m.color;
      ctx.moveTo(px, lineTop);
      ctx.lineTo(px, chartArea.bottom);
      ctx.stroke();
      ctx.setLineDash([]);

      // Small label — color must not be the only cue (a11y / colorblind)
      if (m.label) {
        ctx.font = "600 10px Figtree, sans-serif";
        const tw = ctx.measureText(m.label).width + 10;
        const lx = Math.min(Math.max(px - tw / 2, chartArea.left), chartArea.right - tw);
        ctx.fillStyle = m.color;
        roundRect(ctx, lx, rowY, tw, 14, 4);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(m.label, lx + tw / 2, rowY + 7.5);
      }

      // Peak marker — shape by type (Clinician = filled circle, AI = hollow diamond)
      if (m.y != null && Number.isFinite(m.y)) {
        const py = scales.y.getPixelForValue(m.y);
        ctx.lineWidth = 2;
        if (m.shape === "diamond") {
          ctx.translate(px, py);
          ctx.rotate(Math.PI / 4);
          ctx.fillStyle = "#fff";
          ctx.strokeStyle = m.color;
          ctx.beginPath();
          ctx.rect(-4, -4, 8, 8);
          ctx.fill();
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(px, py, 4.5, 0, Math.PI * 2);
          ctx.fillStyle = m.color;
          ctx.fill();
          ctx.strokeStyle = "#fff";
          ctx.stroke();
        }
      }
      ctx.restore();
    });
  },
};
if (typeof Chart !== "undefined") {
  Chart.register(waveMarkerPlugin);
}

/**
 * Renders the ABR chart for one recording.
 * @param canvas  target <canvas>
 * @param waveform {t,y}
 * @param opts {realV, aiV}
 * @returns Chart instance
 */
function renderABRChart(canvas, waveform, opts = {}) {
  const { realV, aiV } = opts;
  const realY = amplitudeAt(waveform, realV);
  const aiY = amplitudeAt(waveform, aiV);

  const data = waveform.t.map((t, i) => ({ x: t, y: waveform.y[i] }));

  if (canvas._chart) canvas._chart.destroy();

  const chart = new Chart(canvas, {
    type: "line",
    data: {
      datasets: [
        {
          label: "ABR Waveform",
          data,
          borderColor: CONFIG.COLOR.signal,
          borderWidth: 1.8,
          pointRadius: 0,
          tension: 0.25,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false, // medical signal: crisp and deterministic (markers stay in sync with the line)
      interaction: { intersect: false, mode: "index" },
      scales: {
        x: {
          type: "linear",
          min: CONFIG.TIME_MIN,
          max: CONFIG.TIME_MAX,
          title: { display: true, text: "Time (ms)" },
          ticks: { stepSize: 1 },
          grid: { color: CONFIG.COLOR.grid },
        },
        y: {
          title: { display: true, text: "Amplitude (µV)" },
          grid: { color: CONFIG.COLOR.grid },
        },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (items) => `${items[0].parsed.x.toFixed(2)} ms`,
            label: (item) => `${item.parsed.y.toFixed(3)} µV`,
          },
        },
        waveMarkers: {
          markers: [
            realV != null && Number.isFinite(realV)
              ? { x: realV, y: realY, color: CONFIG.COLOR.real, label: "Clinician", shape: "circle", row: 0 }
              : null,
            aiV != null && Number.isFinite(aiV)
              ? { x: aiV, y: aiY, color: CONFIG.COLOR.ai, label: "AI", shape: "diamond", row: 1 }
              : null,
          ].filter(Boolean),
        },
      },
    },
  });

  canvas._chart = chart;
  return chart;
}
