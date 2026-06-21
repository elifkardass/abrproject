# AuditoryAI · ABR Analyzer (Frontend)

A presentation-focused UI built with **plain HTML + Bootstrap + Chart.js**. No build step, no npm.
It reads the `finalversion/` data **live** and never writes anything back.

## Running

Because of browser security, the files must be served over HTTP.
Run from the **repo root** (the folder that contains both `frontend/` and `finalversion/`):

```bash
cd /Users/elifk/Desktop/abrproje\ 3
python3 -m http.server 8000
```

Then open in a browser:

- Analyzer: <http://localhost:8000/frontend/>
- Wave V results: <http://localhost:8000/frontend/results.html>
- Threshold results: <http://localhost:8000/frontend/threshold.html>

> Important: start the server from the **repo root**. The frontend reads the data
> via the relative path `../finalversion/...`; if you start it from a subfolder the paths won't resolve.

## What is read, and from where (all read-only)

| Screen | Source file (`finalversion`) |
|---|---|
| Patient + ABR signal + Wave V | `finalversion/threshold_estimation/data/24_test_threshold_predictions_final.csv` |
| Wave V model metrics & training curves | `finalversion/waveV/results/<model>/<latest run>/summary.json` |
| Threshold estimation results | the same CSV (`predicted_threshold` vs `real_threshold` per ear) |

The Wave V results page finds the **latest run** for each model automatically (the most
recent run that actually contains a `summary.json`, from the http.server directory listing).
If you produce a new run or add new rows in `finalversion/`, just refresh the page and the UI updates.

## Screens

**Analyzer** — search a patient by ID → patient card → dB levels accordion → for each level an
ABR chart with the **Actual Wave V (Clinician, green circle)** and the **Predicted Wave V
(AI, red diamond)**. Below: "Predict Threshold" (experimental) and "Test".

**Wave V results** — confusion matrix, latency MAE by bin, training curves and the per-bin
existence cutoff for the selected model.

**Threshold results** — hearing-threshold estimation on the test set: predicted vs. actual
threshold scatter, error distribution, and agreement within tolerance.

## Notes
- The threshold estimation is experimental; the UI shows the value and chart but does not
  guarantee accuracy.
- The signal preprocessing matches the model `dataset.py`: baseline removal (-1..0 ms),
  then crop to 0–15 ms.
- The only settings to change live in `assets/js/config.js` (paths, colors, window).
