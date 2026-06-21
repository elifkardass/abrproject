/* ============================================================================
 * AuditoryAI — global config
 * All paths are relative to the repo root. The frontend is served from
 * "/frontend/" and reads the model/data files from "/finalversion/". Those
 * files are NEVER written to by the frontend, only read.
 * ==========================================================================*/

const CONFIG = {
  // Model/data root (one level up from the frontend/ folder)
  BACKEND: "../finalversion",

  // Demo data source: patient + signal + actual/AI Wave V + threshold, one row each
  PATIENT_CSV: "../finalversion/threshold_estimation/data/25_test_threshold_predictions_full.csv",
  THRESHOLD_ROUTE_CSV: "../finalversion/threshold_estimation/data/99_test_threshold_confirmed_v5.csv",

  // Results page: the latest run under each model folder is auto-selected
  RESULTS_ROOT: "../finalversion/waveV/results",
  THRESHOLD_RESULTS_ROOT: "../finalversion/threshold_estimation/results/ver5",
  MODELS: ["05_model"],
  DEFAULT_MODEL: "05_model",

  // ABR signal display window (ms)
  TIME_MIN: 0.0,
  TIME_MAX: 15.0,
  BASELINE_MIN: -1.0,
  BASELINE_MAX: 0.0,

  // Colors (aligned with the mockup)
  COLOR: {
    signal: "#3b5bdb",
    real: "#2f9e44",   // Clinician (actual)
    ai: "#e03131",     // AI (predicted)
    grid: "#e9ecef",
  },
};
