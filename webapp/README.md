# SONAR web app

A local, offline web UI on top of BD-USBench. Everything runs on your laptop at
http://127.0.0.1:5050, and no image leaves the machine.

| Page | What it does |
|---|---|
| **Analyze** | Drag in one or many ultrasound stills. Each gets a predicted organ, confidence ring, top-5 candidates and an "uncertain · needs review" flag below an adjustable threshold. You can adjust brightness/contrast for viewing only, step through a batch with ← → keys, and export a CSV. |
| **Results** | Leaderboard of every `results/**/metrics.json` (Tracks A/B/C), per-organ F1, confusion matrix, calibration plot and the most common mix-ups. |
| **Dataset** | Health check of `data/metadata.csv`: images per organ by split, patient leakage, missing files, organs with < 30 training images, sample gallery. |
| **Setup** | Shows what's installed and present, and what to do next. |

## Start

**Mac:** double-click `Start SONAR.command` in the project folder. The first run
installs everything. If macOS blocks it, right-click it → Open.

**Terminal (any OS):**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt -r webapp/requirements.txt && pip install -e .
python -m webapp.app        # or: make ui
```

## What it needs

* **Analyze:** an exported Track A model, i.e. `results/<run>/export/model.torchscript.pt`
  (or `model.onnx`) with its `export_meta.json`. Train on Kaggle and copy `results/` here.
* **Dataset:** `data/metadata.csv` + `data/images/`.
* **Results:** any evaluated runs under `results/`.

Optional env vars: `SONAR_DATA_DIR` (default `data`), `SONAR_RESULTS_DIR`
(default `results`), `SONAR_PORT` (default `5050`).

Research tool for still images only, and not a medical device.
