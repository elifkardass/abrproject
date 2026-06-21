/* ============================================================================
 * Data layer — loads the patient CSV with PapaParse and indexes it by ear_id.
 * Single source: 24_test_threshold_predictions_final.csv (read live from
 * finalversion).
 * ==========================================================================*/

const DataStore = {
  loaded: false,
  signalCols: [],
  earsById: new Map(), // ear_id -> { ...meta, records: [...] }
  patientIndex: new Map(), // id -> [ear_id, ...]
  routeByEar: new Map(), // ear_id -> iterative threshold route summary
  sampleEarIds: [
    "3347_Left",
    "47122_Left",
    "3521_Left",
    "2788_Right",
    "1963_Right",
    "591_Right",
  ],

  // Download + parse the CSV.
  async load() {
    if (this.loaded) return;
    const rows = await new Promise((resolve, reject) => {
      Papa.parse(CONFIG.PATIENT_CSV, {
        download: true,
        header: true,
        dynamicTyping: false,
        skipEmptyLines: true,
        complete: (res) => resolve(res),
        error: (err) => reject(err),
      });
    });
    const routeRows = await new Promise((resolve, reject) => {
      Papa.parse(CONFIG.THRESHOLD_ROUTE_CSV, {
        download: true,
        header: true,
        dynamicTyping: false,
        skipEmptyLines: true,
        complete: (res) => resolve(res),
        error: (err) => reject(err),
      });
    });

    this.signalCols = extractSignalColumns(rows.meta.fields);
    this._index(rows.data);
    this._indexRoutes(routeRows.data);
    this.loaded = true;
  },

  _index(records) {
    for (const r of records) {
      const earId = r["ear_id"];
      if (!earId) continue;

      if (!this.earsById.has(earId)) {
        this.earsById.set(earId, {
          ear_id: earId,
          id: r["id"],
          sex: r["sex"],
          side: r["stimulus side"],
          birth_date: r["birth date"],
          test_date: r["test date"],
          protocol: r["protocol"],
          loss_right: r["loss type - right"],
          loss_left: r["loss type - left"],
          real_threshold: numOrNull(r["real_threshold"]),
          predicted_threshold: numOrNull(r["predicted_threshold"]),
          records: [],
        });
      }
      this.earsById.get(earId).records.push(r);

      const pid = String(r["id"]);
      if (!this.patientIndex.has(pid)) this.patientIndex.set(pid, new Set());
      this.patientIndex.get(pid).add(earId);
    }
  },

  _indexRoutes(records) {
    this.routeByEar.clear();
    for (const r of records) {
      const earId = r["ear_id"];
      if (!earId) continue;
      this.routeByEar.set(earId, r);
    }
  },

  // Search by id or ear_id. Returns a summary list of matching ears.
  search(query) {
    const q = String(query || "").trim().toLowerCase();
    if (!q) return [];
    const out = [];
    for (const [earId, ear] of this.earsById) {
      if (
        earId.toLowerCase().includes(q) ||
        String(ear.id).toLowerCase() === q ||
        String(ear.id).toLowerCase().includes(q)
      ) {
        out.push(ear);
      }
    }
    // Exact id matches first, then by number of levels
    out.sort((a, b) => b.records.length - a.records.length);
    return out.slice(0, 30);
  },

  getEar(earId) {
    return this.earsById.get(earId) || null;
  },

  getRoute(earId) {
    return this.routeByEar.get(earId) || null;
  },

  // A few "good" demo ears: many levels + a defined real threshold.
  sampleEars(n = 8) {
    const curated = this.sampleEarIds
      .map((earId) => this.getEar(earId))
      .filter(Boolean);
    if (curated.length) return curated.slice(0, n);
    const ears = [...this.earsById.values()]
      .filter((e) => e.real_threshold != null)
      .sort((a, b) => b.records.length - a.records.length);
    return ears.slice(0, n);
  },
};

// Groups an ear's recordings by dB level (high to low).
// A dB level may have several recordings; representative = the one with a real Wave V, else the first.
function groupByIntensity(ear) {
  const map = new Map();
  for (const r of ear.records) {
    const db = numOrNull(r["intensity"]);
    if (db == null) continue;
    if (!map.has(db)) map.set(db, []);
    map.get(db).push(r);
  }
  const levels = [...map.entries()]
    .map(([db, recs]) => {
      recs.sort((a, b) => (b["wave5_exists"] === "1" ? 1 : 0) - (a["wave5_exists"] === "1" ? 1 : 0));
      return { db, records: recs, representative: recs[0] };
    })
    .sort((a, b) => b.db - a.db);
  return levels;
}

// Resolves a recording's actual/AI Wave V values and existence info.
function recordWaveInfo(r) {
  const wave5Exists = r["wave5_exists"] === "1" || r["wave5_exists"] === 1;
  const realV = wave5Exists ? numOrNull(r["accurate fifth latency"]) : null;
  const predExists = r["pred_exists_final"] === "1" || r["pred_exists_final"] === 1;
  const aiV = predExists ? numOrNull(r["pred_latency_raw"]) : null;
  return {
    wave5Exists,
    realV,
    predExists,
    aiV,
    predProb: numOrNull(r["pred_exist_prob"]),
    predLabel: r["pred_bin_label"],
  };
}

function numOrNull(v) {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}
