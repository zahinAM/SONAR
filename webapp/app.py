"""SONAR web app — a local UI on top of BD-USBench.

Pages (single-page frontend in webapp/static):
  * Analyze  — drop ultrasound still images, get organ prediction + confidence
  * Results  — compare every evaluated run (results/**/metrics.json)
  * Dataset  — class / split / domain breakdown of data/metadata.csv
  * Setup    — what is present on this machine and what to run next

Run from the repo root:
    python -m webapp.app            # then open http://127.0.0.1:5050

Environment variables (all optional):
    SONAR_RESULTS_DIR   default: results
    SONAR_DATA_DIR      default: data   (expects metadata.csv + images/)
    SONAR_PORT          default: 5050

Still images only: like the rest of this phase, there is no live/video mode.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_DIR = (REPO_ROOT / os.environ.get("SONAR_RESULTS_DIR", "results")).resolve()
DATA_DIR = (REPO_ROOT / os.environ.get("SONAR_DATA_DIR", "data")).resolve()
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB per request


# --------------------------------------------------------------------------- helpers
def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def discover_models() -> list[dict]:
    """Every exported Track A model under the results folder."""
    models = []
    if not RESULTS_DIR.exists():
        return models
    for meta_path in sorted(RESULTS_DIR.glob("**/export_meta.json")):
        meta = _read_json(meta_path) or {}
        fmt = meta.get("format", "torchscript")
        name = "model.torchscript.pt" if fmt == "torchscript" else "model.onnx"
        model_path = meta_path.parent / name
        if not model_path.exists():
            continue
        models.append({
            "id": _rel(model_path),
            "run_name": meta.get("run_name") or meta_path.parent.parent.name,
            "format": fmt,
            "n_classes": len(meta.get("classes", [])),
            "classes": meta.get("classes", []),
            "image_size": meta.get("image_size"),
            "val_macro_f1": meta.get("val_macro_f1"),
            "modified": model_path.stat().st_mtime,
        })
    models.sort(key=lambda m: m["modified"], reverse=True)
    return models


@lru_cache(maxsize=4)
def _load_predictor(model_id: str):
    from bd_usbench.predict.predictor import StillImagePredictor

    path = (REPO_ROOT / model_id).resolve()
    if RESULTS_DIR not in path.parents:
        raise ValueError("Model must live inside the results folder")
    return StillImagePredictor(path, threshold=0.0)


def collect_runs() -> list[dict]:
    runs = []
    if not RESULTS_DIR.exists():
        return runs
    for metrics_file in sorted(RESULTS_DIR.glob("**/metrics.json")):
        m = _read_json(metrics_file)
        if not m:
            continue
        eval_dir = metrics_file.parent
        boot = _read_json(eval_dir / "bootstrap.json") or {}
        images = {
            key: _rel(eval_dir / fname)
            for key, fname in (("confusion", "confusion_matrix.png"),
                               ("reliability", "reliability_diagram.png"))
            if (eval_dir / fname).exists()
        }
        runs.append({
            "id": _rel(eval_dir),
            "run_name": m.get("run_name", eval_dir.parent.name),
            "track": str(m.get("track", "?")).upper(),
            "split": m.get("split"),
            "domain": m.get("domain"),
            "accuracy": m.get("accuracy"),
            "macro_f1": m.get("macro_f1"),
            "macro_f1_ci95": boot.get("macro_f1_ci95"),
            "ece": m.get("ece"),
            "latency_ms": (m.get("latency") or {}).get("mean_ms"),
            "device": m.get("device"),
            "n_samples": m.get("n_samples"),
            "n_unparsed": m.get("n_unparsed", 0),
            "per_class": m.get("per_class", {}),
            "images": images,
            "has_predictions": (eval_dir / "predictions.csv").exists(),
        })
    runs.sort(key=lambda r: r.get("macro_f1") or 0, reverse=True)
    return runs


# --------------------------------------------------------------------------- pages
@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


# --------------------------------------------------------------------------- API
@app.get("/api/status")
def status():
    import importlib.util

    meta_csv = DATA_DIR / "metadata.csv"
    return jsonify({
        "repo": str(REPO_ROOT),
        "data_dir": _rel(DATA_DIR),
        "results_dir": _rel(RESULTS_DIR),
        "data_present": meta_csv.exists(),
        "images_dir_present": (DATA_DIR / "images").exists(),
        "n_models": len(discover_models()),
        "n_runs": len(collect_runs()),
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
        "packages": {
            name: importlib.util.find_spec(name) is not None
            for name in ("torch", "timm", "cv2", "pandas", "sklearn",
                         "transformers", "peft", "open_clip", "onnxruntime")
        },
    })


@app.get("/api/models")
def models():
    return jsonify(discover_models())


@app.post("/api/predict")
def predict():
    model_id = request.form.get("model")
    try:
        threshold = float(request.form.get("threshold", 0.6))
    except ValueError:
        threshold = 0.6
    files = request.files.getlist("images")
    if not model_id:
        return jsonify({"error": "Pick a model first."}), 400
    if not files:
        return jsonify({"error": "No images uploaded."}), 400
    try:
        predictor = _load_predictor(model_id)
    except Exception as exc:  # noqa: BLE001 - surface to the UI
        return jsonify({"error": f"Could not load model: {exc}"}), 400

    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            name = Path(f.filename or "image.png").name
            if Path(name).suffix.lower() not in ALLOWED_EXT:
                out.append({"filename": name, "error": "Unsupported file type"})
                continue
            path = Path(tmp) / name
            f.save(path)
            t0 = time.perf_counter()
            try:
                pred = predictor.predict(path)
            except Exception as exc:  # noqa: BLE001
                out.append({"filename": name, "error": str(exc)})
                continue
            ms = (time.perf_counter() - t0) * 1000
            ranked = sorted(pred.probs.items(), key=lambda kv: kv[1], reverse=True)
            out.append({
                "filename": name,
                "organ": pred.organ,
                "confidence": pred.confidence,
                "uncertain": pred.confidence < threshold,
                "ranked": [{"label": k, "p": v} for k, v in ranked],
                "ms": round(ms, 1),
            })
    return jsonify({"model": model_id, "threshold": threshold, "predictions": out})


@app.get("/api/results")
def results():
    return jsonify(collect_runs())


@app.get("/api/results/predictions")
def run_predictions():
    import pandas as pd

    run_id = request.args.get("run", "")
    path = (REPO_ROOT / run_id / "predictions.csv").resolve()
    if RESULTS_DIR not in path.parents or not path.exists():
        abort(404)
    df = pd.read_csv(path).fillna("")
    wrong = df[df["correct"] == False]  # noqa: E712
    return jsonify({
        "n": int(len(df)),
        "n_wrong": int(len(wrong)),
        "mistakes": wrong.head(200).to_dict(orient="records"),
    })


@app.get("/files/<path:relpath>")
def files(relpath: str):
    """Serve result plots and dataset images (only from results/ and data/)."""
    path = (REPO_ROOT / relpath).resolve()
    if not (RESULTS_DIR in path.parents or DATA_DIR in path.parents):
        abort(404)
    if not path.is_file() or path.suffix.lower() not in ALLOWED_EXT:
        abort(404)
    return send_file(path)


@app.get("/api/dataset")
def dataset():
    import pandas as pd

    meta_csv = DATA_DIR / "metadata.csv"
    if not meta_csv.exists():
        return jsonify({"present": False, "data_dir": _rel(DATA_DIR)})
    df = pd.read_csv(meta_csv, dtype=str).fillna("none")
    image_dir = DATA_DIR / "images"
    missing = [f for f in df["filename"] if not (image_dir / f).exists()]

    def counts(col):
        return df[col].value_counts().to_dict() if col in df else {}

    per_class = (
        df.pivot_table(index="primary_organ", columns="split", values="filename",
                       aggfunc="count", fill_value=0)
        if {"primary_organ", "split"} <= set(df.columns) else pd.DataFrame()
    )
    classes = []
    for organ, row in per_class.iterrows():
        d = {k: int(v) for k, v in row.items()}
        classes.append({"organ": organ, **d, "total": int(sum(d.values()))})
    classes.sort(key=lambda c: c["total"], reverse=True)

    leaks = []
    if {"patient_id", "split"} <= set(df.columns):
        n_splits = df.groupby("patient_id")["split"].nunique()
        leaks = n_splits[n_splits > 1].index.tolist()

    samples = {}
    for organ, grp in df.groupby("primary_organ"):
        files_ = [f for f in grp["filename"].head(6) if (image_dir / f).exists()]
        samples[organ] = [_rel(image_dir / f) for f in files_]

    return jsonify({
        "present": True,
        "data_dir": _rel(DATA_DIR),
        "n_images": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()) if "patient_id" in df else None,
        "splits": counts("split"),
        "domains": counts("domain"),
        "quality": counts("quality"),
        "machines": counts("machine"),
        "planes": counts("plane"),
        "classes": classes,
        "low_classes": [c["organ"] for c in classes if c.get("train", 0) < 30],
        "patient_leaks": leaks[:50],
        "n_missing_files": len(missing),
        "missing_examples": missing[:10],
        "samples": samples,
    })


def main() -> None:
    port = int(os.environ.get("SONAR_PORT", 5050))
    print(f"\n  SONAR is running →  http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
