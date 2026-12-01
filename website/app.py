"""
app.py -- Flask backend for the Ransomware ML Classifier demo website.

Serves the exact same website/index.html, but with predictions computed by the
ORIGINAL scikit-learn pipeline (joblib models) instead of the in-browser copy.

Usage:
    ../.venv/bin/python app.py                 # http://127.0.0.1:5000
    ../.venv/bin/python app.py --host 0.0.0.0  # reachable on your LAN
    ../.venv/bin/python app.py --port 8080

The page auto-detects the backend: on http(s) it calls /api/predict; when the
file is opened directly (file://) it falls back to the embedded model, which
produces identical probabilities (verified by the built-in parity test).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
from flask import Flask, jsonify, request, send_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import FEATURES, MODEL_BASELINE, MODEL_LR, MODEL_RF, ROOT_DIR, TARGET  # noqa: E402

WEBSITE_DIR = Path(__file__).resolve().parent
INDEX = WEBSITE_DIR / "index.html"
REPORT_PDF = WEBSITE_DIR / "REPORT.pdf"

app = Flask(__name__)

# --- models are loaded once, at startup -----------------------------------
print("[loading] trained models ...")
RF = joblib.load(MODEL_RF)
LR = joblib.load(MODEL_LR)
DUMMY = joblib.load(MODEL_BASELINE)
print(f"[ready]   {MODEL_RF.name}, {MODEL_LR.name}, {MODEL_BASELINE.name}")


def _row(payload: dict):
    """Build a 1-column DataFrame in the exact training column order."""
    import pandas as pd

    source = payload.get("features", payload)
    values = {}
    for name in FEATURES:
        raw = source.get(name, None)
        try:
            values[name] = float(raw)
        except (TypeError, ValueError):
            values[name] = None            # missing -> imputed by the pipeline
    return pd.DataFrame([values])[FEATURES]


def _proba(model, row) -> float:
    idx = list(model.classes_).index(1)
    return float(model.predict_proba(row)[0, idx])


@app.get("/")
def index():
    return send_file(INDEX)


@app.get("/api/health")
def health():
    return jsonify(ok=True, model="random_forest", trees=int(RF.named_steps["model"].n_estimators),
                   features=len(FEATURES))


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    row = _row(payload)
    rf = _proba(RF, row)
    lr = _proba(LR, row)
    base = _proba(DUMMY, row)
    threshold = 0.50
    return jsonify(
        rf=rf, lr=lr, baseline=base, threshold=threshold,
        verdict="ransomware" if rf >= threshold else "benign",
        top_features=FEATURES,
    )


@app.get("/REPORT.pdf")
def report():
    if not REPORT_PDF.exists():
        return jsonify(error="REPORT.pdf not found - run: python src/build_report_html.py"), 404
    return send_file(REPORT_PDF, as_attachment=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ransomware ML Classifier demo server")
    parser.add_argument("--host", default="127.0.0.1",
                        help="use 0.0.0.0 to expose it on your LAN for the demo")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    if not INDEX.exists():
        sys.exit("[error] website/index.html missing - run: python src/build_website.py")

    print(f"[serve]  http://{args.host}:{args.port}")
    print("[serve]  Ctrl+C to stop")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
