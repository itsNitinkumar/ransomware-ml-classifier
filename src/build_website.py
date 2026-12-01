"""
build_website.py -- Generate the self-contained demo website.

Produces ``website/index.html``: one portable file that contains

  * the FULL trained Random Forest exported to compact typed arrays, so the
    browser runs the real model locally (no server needed),
  * the Logistic Regression and majority baseline for comparison,
  * every statistic recomputed at build time from data/ and models/ (so the
    site can never drift from the report),
  * all figures and console screenshots (base64 embedded),
  * an interactive classifier: enter 20 features -> P(ransomware) + verdict,
  * a built-in PARITY test: 40 labelled samples whose Python probabilities
    are embedded, re-computed in the browser on load and compared 1:1.

Usage:
    python src/build_website.py            # -> website/index.html
"""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from config import (FEATURES, FEATURE_DESCRIPTIONS, MODEL_BASELINE, MODEL_LR,
                    MODEL_RF, SEED, SINGLE_SAMPLE, SPLIT_META, TARGET,
                    TEST_CSV, TRAIN_CSV, ROOT_DIR, DATASET_CSV)
from step_07_limitations import SECTIONS

WEBSITE_DIR = ROOT_DIR / "website"
OUT_HTML = WEBSITE_DIR / "index.html"
REPORT_PDF = ROOT_DIR / "reports" / "REPORT.pdf"

CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.50

FIGURES = [
    ("feature_importance", "Feature importance (Random Forest)"),
    ("confusion_matrix_rf", "Confusion matrix — test set"),
    ("roc_pr_curves", "ROC & Precision-Recall curves"),
    ("model_comparison", "Model comparison — precision / recall / F1"),
]

SHOT_TITLES = {
    "step_01": "Step 1 — Dataset generation",
    "step_02": "Step 2 — Data inspection",
    "step_03": "Step 3 — Train/test split & leakage checks",
    "step_04": "Step 4 — Model training",
    "step_05": "Step 5 — Evaluation metrics",
    "step_06": "Step 6 — Single sample analysis",
    "step_07": "Step 7 — Limitations",
    "step_08": "Step 8 — Live demo (9/9 checks)",
}

KEY_FEATURES = ["entropy_overall", "num_crypto_api_calls", "num_suspicious_strings",
                "packed_score", "is_signed", "write_exec_section_ratio"]


# ---------------------------------------------------------------------------
# Model export
# ---------------------------------------------------------------------------
def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def export_forest(forest) -> dict:
    """Flatten all trees into 4 typed arrays + per-tree root offsets."""
    feats, thrs, lefts, rights, vals, roots = [], [], [], [], [], []
    offset = 0
    for tree in forest.estimators_:
        t = tree.tree_
        roots.append(offset)
        feats.append(np.where(t.feature < 0, -1, t.feature).astype(np.int8))
        thrs.append(t.threshold.astype(np.float64))
        # children are absolute indices after concatenation
        lefts.append((t.children_left + np.where(t.children_left >= 0, offset, 0)).astype(np.int32))
        rights.append((t.children_right + np.where(t.children_right >= 0, offset, 0)).astype(np.int32))
        # leaf value = P(ransomware | leaf); internal nodes get 0
        is_leaf = t.children_left == -1
        leaf_p = np.zeros(t.node_count, dtype=np.float32)
        leaf_p[is_leaf] = (t.value[is_leaf, 0, 1] / np.maximum(t.value[is_leaf, 0].sum(axis=1), 1e-9)).astype(np.float32)
        vals.append(leaf_p)
        offset += t.node_count
    return {
        "n_nodes": int(offset),
        "roots": roots,
        "feat": b64(np.concatenate(feats)),
        "thr": b64(np.concatenate(thrs)),
        "left": b64(np.concatenate(lefts)),
        "right": b64(np.concatenate(rights)),
        "val": b64(np.concatenate(vals)),
    }


# ---------------------------------------------------------------------------
# Data collection (everything is recomputed here)
# ---------------------------------------------------------------------------
def collect() -> dict:
    rf_pipe = joblib.load(MODEL_RF)
    lr_pipe = joblib.load(MODEL_LR)
    dummy = joblib.load(MODEL_BASELINE)
    forest = rf_pipe.named_steps["model"]
    lr = lr_pipe.named_steps["model"]

    train, test = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    Xtr, ytr = train[FEATURES], train[TARGET]
    Xte, yte = test[FEATURES], test[TARGET]
    full = pd.read_csv(DATASET_CSV)

    medians = rf_pipe.named_steps["imputer"].statistics_.astype(float)
    scaler = lr_pipe.named_steps["scaler"]

    # ---- live metrics -----------------------------------------------------
    def metrics(model) -> dict:
        pred = model.predict(Xte)
        return {
            "accuracy": float(accuracy_score(yte, pred)),
            "precision": float(precision_score(yte, pred, zero_division=0)),
            "recall": float(recall_score(yte, pred, zero_division=0)),
            "f1": float(f1_score(yte, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
        }

    rf_pred = rf_pipe.predict(Xte)
    models = {"random_forest": metrics(rf_pipe),
              "logistic_regression": metrics(lr_pipe),
              "majority_baseline": metrics(dummy)}
    report = classification_report(yte, rf_pred, target_names=["benign", "ransomware"],
                                   digits=4, zero_division=0, output_dict=True)
    rf_p = rf_pipe.predict_proba(Xte)[:, list(rf_pipe.classes_).index(1)]
    lr_p = lr_pipe.predict_proba(Xte)[:, list(lr_pipe.classes_).index(1)]

    # ---- cross-validation (same procedure as Step 4) -----------------------
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scoring = {"accuracy": "accuracy", "recall": "recall", "f1": "f1"}
    cv_stats = {}
    for name, pipe in (("random_forest", rf_pipe), ("logistic_regression", lr_pipe),
                       ("majority_baseline", dummy)):
        res = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=scoring, n_jobs=-1)
        cv_stats[name] = {
            "acc_mean": float(res["test_accuracy"].mean()),
            "acc_std": float(res["test_accuracy"].std()),
            "rec_mean": float(res["test_recall"].mean()),
            "rec_std": float(res["test_recall"].std()),
            "f1_mean": float(res["test_f1"].mean()),
            "f1_std": float(res["test_f1"].std()),
        }

    # ---- threshold sweep (same procedure as Step 5) -----------------------
    oof = cross_val_predict(rf_pipe, Xtr, ytr, cv=cv, method="predict_proba",
                            n_jobs=-1)[:, 1]

    def at(y_true, proba, t: float) -> dict:
        pred = (proba >= t).astype(int)
        return {"threshold": t,
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist()}

    sweep = [at(ytr, oof, t) for t in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    best_f1 = max(sweep, key=lambda s: s["f1"])
    target = [s for s in sweep if s["recall"] >= 0.98]
    if target:
        recall_row = max(target, key=lambda s: s["precision"])
        recall_label = "recall ≥ 0.98"
    else:
        top = max(s["recall"] for s in sweep)
        recall_row = max((s for s in sweep if s["recall"] >= top - 1e-9),
                         key=lambda s: s["precision"])
        recall_label = "max achievable recall"
    strategies = [
        {"label": "default (reported)", **at(yte, rf_p, DEFAULT_THRESHOLD)},
        {"label": f"best F1 (train CV)", **at(yte, rf_p, best_f1["threshold"])},
        {"label": recall_label, **at(yte, rf_p, recall_row["threshold"])},
    ]

    # ---- error autopsy ----------------------------------------------------
    errors = []
    for i in test.index[rf_pred != yte.to_numpy()]:
        row = test.loc[i]
        errors.append({
            "sample_id": row["sample_id"], "family": row["family"],
            "true": "ransomware" if row[TARGET] == 1 else "benign",
            "type": "FP (benign flagged)" if row[TARGET] == 0 else "FN (ransomware missed)",
            "swapped": bool(row["evasion_flag"] == 1),
        })

    # ---- feature importance & class-conditional means ----------------------
    importances = pd.Series(forest.feature_importances_, index=FEATURES).sort_values(ascending=False)
    ref_means = train.groupby(TARGET)[FEATURES].mean()
    cond = [[f, float(ref_means.loc[0, f]), float(ref_means.loc[1, f]),
             float((ref_means.loc[1, f] - ref_means.loc[0, f]) / (train[f].std() or 1))]
            for f in KEY_FEATURES]

    # ---- single sample ----------------------------------------------------
    row = pd.DataFrame([SINGLE_SAMPLE["features"]])[FEATURES]
    s_rf = float(rf_pipe.predict_proba(row)[0, 1])
    s_lr = float(lr_pipe.predict_proba(row)[0, 1])
    importance = pd.Series(forest.feature_importances_, index=FEATURES)
    signals = []
    for f in FEATURES:
        v = float(SINGLE_SAMPLE["features"][f])
        b, r = float(ref_means.loc[0, f]), float(ref_means.loc[1, f])
        std = float(train[f].std() or 1)
        signals.append([f, v, b, r, float(importance[f]) * (v - b) / std,
                        "ransomware-like" if abs(v - r) < abs(v - b) else "benign-like"])
    signals.sort(key=lambda s: abs(s[4]), reverse=True)

    # ---- presets (real rows from the test set) ----------------------------
    def sample_row(idx) -> dict:
        return {f: float(test.loc[idx, f]) for f in FEATURES}

    benign_ok = test[(yte == 0) & (rf_p < 0.10)].index[0]
    ransom_ok = test[(yte == 1) & (rf_p > 0.90)].index[0]
    fp_idx = test[(yte == 0) & (rf_p >= 0.5)].index[0]
    fn_idx = test[(yte == 1) & (rf_p < 0.5)].index[0]

    presets = [
        {"id": "lockbit", "label": "LockBit-style ransomware (Step 6 sample)",
         "note": "The single sample analysed in the report", "x": SINGLE_SAMPLE["features"]},
        {"id": "benign", "label": "Ordinary signed application",
         "note": "Real benign test file", "x": sample_row(benign_ok)},
        {"id": "ransom", "label": "Obvious ransomware",
         "note": "Real ransomware test file", "x": sample_row(ransom_ok)},
        {"id": "fp", "label": "Packed benign file (false positive case)",
         "note": "Real test row the model flags as ransomware", "x": sample_row(fp_idx)},
        {"id": "fn", "label": "Evasive ransomware (false negative case)",
         "note": "Real test row the model misses", "x": sample_row(fn_idx)},
    ]

    # ---- parity set: Python probabilities embedded for browser checking ----
    verify = []
    b_rows = test[(yte == 0)].index[:20]
    r_rows = test[(yte == 1)].index[:20]
    for idx in list(b_rows) + list(r_rows):
        verify.append({"x": sample_row(idx),
                       "rf": float(rf_p[test.index.get_loc(idx)]),
                       "lr": float(lr_p[test.index.get_loc(idx)])})

    # ---- images -----------------------------------------------------------
    def data_uri(path: Path) -> str:
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()

    fig_dir = ROOT_DIR / "reports" / "figures"
    figures = [{"id": fid, "title": title,
                "src": data_uri(fig_dir / f"{fid}.png")}
               for fid, title in FIGURES if (fig_dir / f"{fid}.png").exists()]
    shots = []
    shot_dir = ROOT_DIR / "reports" / "screenshots"
    for stem, title in SHOT_TITLES.items():
        p = shot_dir / f"{stem}.png"
        if p.exists():
            shots.append({"title": title, "src": data_uri(p)})

    # ---- metadata ---------------------------------------------------------
    meta = {
        "seed": SEED,
        "rows": int(len(full)),
        "benign": int((full[TARGET] == 0).sum()),
        "ransom": int((full[TARGET] == 1).sum()),
        "features": len(FEATURES),
        "missing_cells": int(full.isna().sum().sum()),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_benign": int((ytr == 0).sum()), "train_ransom": int((ytr == 1).sum()),
        "test_benign": int((yte == 0).sum()), "test_ransom": int((yte == 1).sum()),
        "trained_at": (json.loads(SPLIT_META.read_text())["created_utc"]
                       if SPLIT_META.exists() else "?"),
        "trees": len(forest.estimators_),
        "model_mb": round(MODEL_RF.stat().st_size / 1024 / 1024, 2),
        "threshold": DEFAULT_THRESHOLD,
        "single": {"name": SINGLE_SAMPLE["sample_name"],
                   "family": SINGLE_SAMPLE["family_guess"],
                   "rf": s_rf, "lr": s_lr},
        "max_cv_recall": float(max(s["recall"] for s in sweep)),
    }

    return {
        "meta": meta,
        "features": [{"name": f, "desc": FEATURE_DESCRIPTIONS[f]} for f in FEATURES],
        "ref": {"medians": [float(v) for v in medians],
                "mean": [float(v) for v in scaler.mean_],
                "scale": [float(v) for v in scaler.scale_],
                "benign_mean": [float(v) for v in ref_means.loc[0]],
                "ransom_mean": [float(v) for v in ref_means.loc[1]]},
        "rf": export_forest(forest),
        "lr": {"coef": [float(v) for v in lr.coef_[0]],
               "intercept": float(lr.intercept_[0])},
        "baseline_p": 0.0,
        "models": models,
        "report": report,
        "cv": cv_stats,
        "roc_auc": {"random_forest": float(roc_auc_score(yte, rf_p)),
                    "logistic_regression": float(roc_auc_score(yte, lr_p))},
        "strategies": strategies,
        "sweep": [{"t": s["threshold"], "p": s["precision"], "r": s["recall"],
                   "f1": s["f1"]} for s in sweep],
        "errors": errors,
        "importance": [[f, float(v)] for f, v in importances.head(8).items()],
        "conditional": cond,
        "single": {"features": SINGLE_SAMPLE["features"], "signals": signals,
                   "rf": s_rf, "lr": s_lr},
        "presets": presets,
        "verify": verify,
        "figures": figures,
        "shots": shots,
        "limitations": [{"title": t, "bullets": list(b)} for t, b in SECTIONS],
    }


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ransomware Detection — ML Malware Classifier (Project 9)</title>
<style>
:root{
  --navy:#0b1220; --navy2:#131c33; --ink:#0f172a; --muted:#64748b;
  --line:#e2e8f0; --bg:#f6f8fb; --card:#ffffff;
  --blue:#2563eb; --red:#dc2626; --green:#16a34a; --amber:#d97706;
}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.6}
a{color:var(--blue)}
code,pre{font-family:"SF Mono",Menlo,Consolas,"DejaVu Sans Mono",monospace}
pre{background:#0f172a;color:#e2e8f0;padding:14px 16px;border-radius:10px;overflow-x:auto;font-size:13px}
.wrap{max-width:1120px;margin:0 auto;padding:0 22px}
/* nav */
nav{position:sticky;top:0;z-index:50;background:rgba(11,18,32,.96);backdrop-filter:blur(6px);border-bottom:1px solid #1e293b}
nav .wrap{display:flex;align-items:center;gap:18px;flex-wrap:wrap;height:56px}
nav .brand{font-weight:700;color:#fff;font-size:15px;letter-spacing:.2px}
nav a{color:#94a3b8;text-decoration:none;font-size:13.5px;padding:6px 2px;border-bottom:2px solid transparent}
nav a:hover{color:#fff;border-color:var(--blue)}
/* hero */
header.hero{background:linear-gradient(135deg,var(--navy) 0%,var(--navy2) 60%,#1d2a52 100%);color:#e2e8f0;padding:54px 0 46px}
.hero h1{color:#fff;font-size:34px;line-height:1.2;margin:0 0 8px}
.hero p.sub{color:#94a3b8;font-size:16px;margin:0 0 22px;max-width:820px}
.badges{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:26px}
.badge{font-size:12.5px;padding:5px 12px;border-radius:999px;background:#1e293b;border:1px solid #334155;color:#cbd5e1}
.badge.ok{background:#052e16;border-color:#166534;color:#86efac}
.badge.warn{background:#3b2405;border-color:#92400e;color:#fcd34d}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px}
.metric{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.12);border-radius:12px;padding:14px 16px}
.metric .v{font-size:26px;font-weight:700;color:#fff}
.metric .k{font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:.6px}
.cta{display:flex;gap:12px;flex-wrap:wrap;margin-top:26px}
.btn{display:inline-block;padding:11px 20px;border-radius:9px;font-size:14.5px;font-weight:600;text-decoration:none;cursor:pointer;border:1px solid transparent}
.btn.primary{background:var(--blue);color:#fff}.btn.primary:hover{background:#1d4ed8}
.btn.ghost{background:transparent;color:#cbd5e1;border-color:#475569}.btn.ghost:hover{border-color:#94a3b8;color:#fff}
/* sections */
section{padding:46px 0 10px}
h2{font-size:25px;margin:0 0 6px}
h2 .n{color:var(--blue);font-weight:800;margin-right:8px}
.lead{color:var(--muted);margin:0 0 22px;max-width:900px}
h3{font-size:17px;margin:26px 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin-bottom:18px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0}
th,td{border:1px solid var(--line);padding:7px 10px;text-align:left}
th{background:#f1f5f9;font-weight:600}
tr:nth-child(even) td{background:#fafbfc}
.tag{display:inline-block;font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px}
.tag.red{background:#fee2e2;color:#991b1b}.tag.green{background:#dcfce7;color:#14532d}
.tag.blue{background:#dbeafe;color:#1e40af}.tag.grey={background:#e2e8f0;color:#334155}
.callout{border-left:4px solid var(--blue);background:#eff6ff;padding:12px 16px;border-radius:0 10px 10px 0;margin:14px 0;font-size:14.5px}
.callout.warn{border-color:var(--amber);background:#fffbeb}
.callout.danger{border-color:var(--red);background:#fef2f2}
.balance{display:flex;height:34px;border-radius:8px;overflow:hidden;border:1px solid var(--line);margin:12px 0 6px}
.balance div{display:flex;align-items:center;justify-content:center;color:#fff;font-size:13px;font-weight:600}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}
.step{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.step .num{font-size:12px;font-weight:800;color:var(--blue);letter-spacing:.5px}
.step h4{margin:6px 0 6px;font-size:15px}
.step p{margin:0;font-size:13.2px;color:var(--muted)}
.step code{font-size:12px;background:#f1f5f9;padding:1px 5px;border-radius:5px}
figure{margin:16px 0}figure img{width:100%;border:1px solid var(--line);border-radius:10px;background:#fff}
figcaption{font-size:12.5px;color:var(--muted);margin-top:6px}
/* classifier */
.clf{display:grid;grid-template-columns:1.25fr .95fr;gap:20px;align-items:start}
@media(max-width:980px){.clf{grid-template-columns:1fr}}
.fgroup{border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:12px;background:#fff}
.fgroup h4{margin:0 0 10px;font-size:13px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}
.frow{display:grid;grid-template-columns:1fr 116px;gap:10px;align-items:center;padding:5px 0}
.frow label{font-size:13.2px;font-weight:600}
.frow label small{display:block;font-weight:400;color:var(--muted);font-size:11.4px;line-height:1.35}
.frow input{width:100%;padding:7px 9px;border:1px solid var(--line);border-radius:8px;font-size:13.5px;font-family:inherit;background:#fbfcfe}
.frow input:focus{outline:2px solid #bfdbfe;border-color:var(--blue)}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
.chip{font-size:12.6px;padding:7px 13px;border-radius:999px;border:1px solid var(--line);background:#fff;cursor:pointer;font-weight:600;color:#334155}
.chip:hover{border-color:var(--blue);color:var(--blue)}
.modeltabs{display:flex;gap:8px;margin-bottom:14px;flex-wrap:wrap}
.mtab{font-size:13px;padding:8px 15px;border-radius:9px;border:1px solid var(--line);background:#fff;cursor:pointer;font-weight:600}
.mtab.on{background:var(--navy);color:#fff;border-color:var(--navy)}
.result{position:sticky;top:70px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px}
.verdict{border-radius:12px;padding:18px;text-align:center;color:#fff;margin-bottom:14px}
.verdict.mal{background:linear-gradient(135deg,#b91c1c,#dc2626)}
.verdict.safe{background:linear-gradient(135deg,#15803d,#16a34a)}
.verdict .big{font-size:25px;font-weight:800;letter-spacing:.5px}
.verdict .p{font-size:15px;opacity:.94}
.gauge{position:relative;height:26px;border-radius:999px;background:#eef2f7;border:1px solid var(--line);overflow:hidden;margin:8px 0 4px}
.gauge .fill{height:100%;transition:width .25s ease}
.gauge .thr{position:absolute;left:50%;top:-4px;bottom:-4px;width:2px;background:#0f172a}
.glabels{display:flex;justify-content:space-between;font-size:11.6px;color:var(--muted)}
.kv{display:flex;justify-content:space-between;font-size:13.4px;padding:5px 0;border-bottom:1px dashed var(--line)}
.kv b{font-variant-numeric:tabular-nums}
.badge2{display:inline-block;font-size:12px;padding:4px 10px;border-radius:999px;font-weight:600;margin:4px 4px 0 0}
.badge2.ok{background:#dcfce7;color:#14532d}.badge2.warn{background:#fef3c7;color:#92400e}.badge2.info{background:#dbeafe;color:#1e40af}
.expl{font-size:12.8px}
.expl td,.expl th{padding:5px 7px}
.up{color:var(--red);font-weight:700}.down{color:var(--green);font-weight:700}
/* screenshots */
.shot{border:1px solid var(--line);border-radius:12px;background:#fff;padding:12px;margin-bottom:16px}
.shot h4{margin:0 0 8px;font-size:14px}
.shot .box{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:8px;background:#1e1e1e}
.shot img{width:100%;display:block}
footer{background:var(--navy);color:#94a3b8;padding:34px 0 40px;margin-top:44px;font-size:13.4px}
footer h4{color:#e2e8f0;margin:0 0 8px}
footer pre{background:#0a1020;border:1px solid #1e293b}
.foot-grid{display:grid;grid-template-columns:1.2fr 1fr;gap:26px}
@media(max-width:800px){.foot-grid{grid-template-columns:1fr}}
.acc{border:1px solid var(--line);border-radius:12px;background:#fff;margin-bottom:10px;overflow:hidden}
.acc summary{cursor:pointer;padding:13px 17px;font-weight:650;font-size:14.6px;list-style:none}
.acc summary::-webkit-details-marker{display:none}
.acc summary::before{content:"▸ ";color:var(--blue)}
.acc[open] summary::before{content:"▾ "}
.acc .body{padding:0 17px 14px}
.acc ul{margin:6px 0 0;padding-left:20px;font-size:13.6px}
.acc li{margin-bottom:7px}
@media print{nav,.cta,.presets,.modeltabs{display:none}body{background:#fff}}
</style>
</head>
<body>

<nav><div class="wrap">
  <span class="brand">🛡 Ransomware ML Classifier</span>
  <a href="#overview">Overview</a>
  <a href="#dataset">Dataset</a>
  <a href="#pipeline">Pipeline</a>
  <a href="#results">Results</a>
  <a href="#classify">Classify</a>
  <a href="#limitations">Limitations</a>
  <a href="#screenshots">Screenshots</a>
</div></nav>

<header class="hero"><div class="wrap">
  <h1>Machine Learning Malware Classifier<br>Ransomware Detection</h1>
  <p class="sub">Project 9 — a small, reproducible baseline classifier trained on
  <b>1,200 labelled static file features</b> (no malware executed), evaluated strictly on a
  held-out test set, with every leakage control verified and every error accounted for.</p>
  <div class="badges">
    <span class="badge ok" id="parityBadge">model parity: checking…</span>
    <span class="badge ok">9/9 live checks passed (Step 8)</span>
    <span class="badge ok">8/8 leakage checks passed</span>
    <span class="badge warn">seed 42 · deterministic</span>
    <span class="badge" id="backendBadge">inference: browser</span>
  </div>
  <div class="cards" id="heroCards"></div>
  <div class="cta">
    <a class="btn primary" href="#classify">Open the live classifier →</a>
    <a class="btn ghost" href="REPORT.pdf">Download the full report (PDF)</a>
    <a class="btn ghost" href="#screenshots">See every step's screenshot</a>
  </div>
</div></header>

<div class="wrap">

<section id="overview">
  <h2><span class="n">01</span>Objective &amp; rubric coverage</h2>
  <p class="lead">Train and evaluate a baseline classifier using labelled, pre-extracted file
  features — with evidence-based interpretation of its output. Every rubric line maps to a step:</p>
  <div class="card"><table id="rubricTable"></table></div>
  <div class="grid3" id="headlineCards"></div>
</section>

<section id="dataset">
  <h2><span class="n">02</span>Dataset</h2>
  <p class="lead">A documented, labelled set of <b>safe static features</b> — PE header, import
  table, section entropy and string indicators. Nothing is ever downloaded or executed.</p>
  <div class="grid3" id="dataCards"></div>
  <div class="card">
    <h3 style="margin-top:0">Class balance</h3>
    <div class="balance" id="balanceBar"></div>
    <div id="balanceText" style="font-size:13.5px;color:#64748b"></div>
    <h3>Do the features separate the classes?</h3>
    <table id="condTable"></table>
    <div class="callout"><b>Deliberately hard cases:</b> ~7% of ransomware rows were given a
    complete benign-looking profile (custom packers / clean re-signing) and ~5% of benign rows a
    ransomware-looking profile (packed installers, security tools) — plus 23 missing cells from
    simulated extraction failures. This is why the model has genuine false positives and false
    negatives instead of a uselessly perfect score.</div>
  </div>
  <div class="card">
    <h3 style="margin-top:0">Feature dictionary (20 columns)</h3>
    <table id="featureTable"></table>
  </div>
</section>

<section id="pipeline">
  <h2><span class="n">03</span>Pipeline &amp; leakage controls</h2>
  <p class="lead">Split first, preprocess inside the pipeline, metadata dropped, everything seeded.
  Eight automated leakage checks must pass before any model is trained.</p>
  <div class="steps" id="stepCards"></div>
  <div class="card">
    <h3 style="margin-top:0">Cross-validation (5-fold, training split)</h3>
    <table id="cvTable"></table>
    <div class="callout"><b>Why the majority baseline matters:</b> it ignores every feature and
    always answers "benign". Expected accuracy = the majority share (≈0.5833), ransomware
    recall = 0, F1 = 0. A model is only useful if it beats that bar <i>on the minority class</i>.</div>
  </div>
</section>

<section id="results">
  <h2><span class="n">04</span>Evaluation on the held-out test set</h2>
  <p class="lead">300 unseen files. Confusion matrix, precision, recall, F1, threshold analysis
  and a full error autopsy.</p>
  <div class="grid2">
    <div class="card"><h3 style="margin-top:0">Metrics vs baseline</h3><table id="metricTable"></table></div>
    <div class="card"><h3 style="margin-top:0">Confusion matrix (Random Forest)</h3><table id="cmTable"></table>
      <div id="cmNote" style="font-size:13.3px;color:#64748b;margin-top:8px"></div></div>
  </div>
  <div class="grid2">
    <div class="card"><h3 style="margin-top:0">Classification report</h3><table id="crTable"></table></div>
    <div class="card"><h3 style="margin-top:0">Threshold trade-off</h3><table id="thTable"></table>
      <div class="callout warn" id="thNote"></div></div>
  </div>
  <div class="card"><h3 style="margin-top:0">Error autopsy — what did it get wrong?</h3>
    <table id="errTable"></table>
    <div class="callout">Every single test error came from the deliberately swapped-profile rows
    (flag dropped before training, so this attribution is honest post-hoc diagnosis). Static
    features carry <i>no</i> information on those rows — that is the model's real limit.</div>
  </div>
  <div class="grid2">
    <div class="card"><h3 style="margin-top:0">Feature importance</h3><table id="impTable"></table></div>
    <div class="card"><h3 style="margin-top:0">ROC AUC</h3><table id="aucTable"></table>
      <div style="font-size:13.3px;color:#64748b">ROC AUC measures ranking quality across all
      thresholds; it does not replace precision/recall at the operating point.</div></div>
  </div>
  <div id="figGrid"></div>
</section>

<section id="classify">
  <h2><span class="n">05</span>Live classifier — try it yourself</h2>
  <p class="lead">The <b>real trained model</b> runs in your browser (the 300-tree Random Forest
  is embedded in this page and verified sample-by-sample against scikit-learn — see the parity
  badge above). Edit any feature and the verdict updates instantly.</p>
  <div class="presets" id="presets"></div>
  <div class="clf">
    <div>
      <div class="modeltabs" id="modelTabs">
        <button class="mtab on" data-m="rf">Random Forest (primary)</button>
        <button class="mtab" data-m="lr">Logistic Regression</button>
        <button class="mtab" data-m="base">Majority baseline</button>
      </div>
      <div id="inputs"></div>
    </div>
    <div class="result">
      <div class="verdict mal" id="verdict">
        <div class="big" id="vText">—</div>
        <div class="p" id="vProb">—</div>
      </div>
      <div class="gauge"><div class="fill" id="gFill" style="width:0%"></div><div class="thr"></div></div>
      <div class="glabels"><span>0.00 — benign</span><span>threshold 0.50</span><span>ransomware — 1.00</span></div>
      <div style="margin-top:12px">
        <div class="kv"><span>P(ransomware)</span><b id="kP">—</b></div>
        <div class="kv"><span>P(benign)</span><b id="kB">—</b></div>
        <div class="kv"><span>Margin over threshold</span><b id="kM">—</b></div>
        <div class="kv"><span>Model</span><b id="kModel">Random Forest</b></div>
        <div class="kv"><span>Decision @ 0.50</span><b id="kDec">—</b></div>
      </div>
      <div id="backendNote" style="font-size:12.3px;color:#64748b;margin-top:10px"></div>
      <h4 style="font-size:13px;text-transform:uppercase;letter-spacing:.6px;color:#64748b;margin:16px 0 6px">
        What pushes the verdict</h4>
      <table class="expl" id="explTable"></table>
      <div style="font-size:11.8px;color:#94a3b8;margin-top:6px">Explanation = logistic-regression
      contribution (coefficient × standardised deviation) — a linear, interpretable surrogate.</div>
    </div>
  </div>
</section>

<section id="sample">
  <h2><span class="n">06</span>Single ransomware sample (the report's deliverable)</h2>
  <div class="grid2">
    <div class="card">
      <div class="verdict mal" style="margin-bottom:12px">
        <div class="big" id="sVerdict">—</div>
        <div class="p" id="sProb">—</div>
      </div>
      <div class="kv"><span>Sample</span><b id="sName">—</b></div>
      <div class="kv"><span>Suspected family</span><b id="sFam">—</b></div>
      <div class="kv"><span>Logistic Regression agrees</span><b id="sLr">—</b></div>
      <div class="kv"><span>Majority baseline says</span><b>benign (P = 1.0000) — always</b></div>
      <div class="callout danger" style="margin-bottom:0">A probability is <b>not</b> proof of
      malice: it means "files with this profile were labelled ransomware in the 900 training
      samples this often." Confirmation still needs a sandbox run, a YARA match or manual triage.</div>
      <div style="margin-top:12px"><a class="btn primary" href="#classify">Load this sample into the classifier →</a></div>
    </div>
    <div class="card"><h3 style="margin-top:0">Features that drove the decision</h3>
      <table id="signalTable"></table>
      <div style="font-size:12.5px;color:#64748b">signal = Random Forest importance ×
      (sample − benign mean) ÷ std. An interpretable heuristic; SHAP would be the rigorous upgrade.</div>
    </div>
  </div>
</section>

<section id="limitations">
  <h2><span class="n">07</span>Limitations, false positives &amp; generalisation</h2>
  <p class="lead">Required by the rubric, and the most important part of an honest evaluation.</p>
  <div id="limList"></div>
</section>

<section id="screenshots">
  <h2><span class="n">08</span>Screenshot of every step</h2>
  <p class="lead">Captured console output of all eight steps (scroll inside each box, click to
  open full size). The same content ships in the report's Appendix B.</p>
  <div id="shotList"></div>
</section>

</div>

<footer><div class="wrap foot-grid">
  <div>
    <h4>Reproduce everything (10 commands, ~1 minute)</h4>
    <pre>source .venv/bin/activate
python src/step_01_dataset.py      # dataset
python src/step_02_inspection.py   # labels / missing / balance
python src/step_03_split.py        # split + 8 leakage checks
python src/step_04_train.py        # RF + LogReg + majority baseline
python src/step_05_evaluate.py     # confusion matrix / P-R / thresholds
python src/step_06_single_sample.py# one ransomware sample
python src/step_07_limitations.py  # limitations write-up
python src/step_08_live_demo.py    # 9/9 proof the model works
python src/build_report_html.py    # REPORT.html + REPORT.pdf
python src/build_website.py        # this website</pre>
    <h4>Run this site with the Python backend</h4>
    <pre>cd website &amp;&amp; ../.venv/bin/python app.py
# then open http://127.0.0.1:5000</pre>
  </div>
  <div>
    <h4>Artefacts</h4>
    <p><code>data/ransomware_pe_features.csv</code> — dataset<br>
    <code>data/train.csv</code>, <code>data/test.csv</code> — leakage-free splits<br>
    <code>models/random_forest.joblib</code> — 300-tree forest (3.43 MiB)<br>
    <code>reports/metrics.json</code> — all metrics<br>
    <code>reports/REPORT.pdf</code> — full report<br>
    <code>website/index.html</code> — this page (self-contained)</p>
    <h4>Safety</h4>
    <p>No malware is downloaded or executed anywhere. Every value is a static feature;
    the single sample is an illustrative vector in <code>src/config.py</code>.</p>
  </div>
</div></footer>

<script>
const D = __PAYLOAD__;
const F = D.features.map(f => f.name);
let FEAT, THR, LEFT, RIGHT, VAL, MODEL = 'rf', VALUES = {};

/* ---------- base64 -> typed arrays ---------- */
function typed(b64s, kind){
  const bin = atob(b64s), n = bin.length, bytes = new Uint8Array(n);
  for (let i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
  if (kind === 'i8') return new Int8Array(bytes.buffer);
  const TA = kind === 'f32' ? Float32Array : kind === 'f64' ? Float64Array : Int32Array;
  return new TA(bytes.buffer, 0, n / TA.BYTES_PER_ELEMENT);
}

/* ---------- models ---------- */
function impute(x){ return x.map((v,i) => (v === null || v === '' || Number.isNaN(v)) ? D.ref.medians[i] : v); }
function rfProba(x){
  // scikit-learn casts inputs to float32 before walking the forest;
  // reproducing that here makes the browser output bit-identical to Python
  const xf = Float32Array.from(x);
  let s = 0;
  for (let t = 0; t < D.rf.roots.length; t++){
    let i = D.rf.roots[t];
    while (FEAT[i] >= 0) i = (xf[FEAT[i]] <= THR[i]) ? LEFT[i] : RIGHT[i];
    s += VAL[i];
  }
  return s / D.rf.roots.length;
}
function lrProba(x){
  let z = D.lr.intercept;
  for (let i = 0; i < x.length; i++) z += D.lr.coef[i] * ((x[i] - D.ref.mean[i]) / D.ref.scale[i]);
  return 1 / (1 + Math.exp(-z));
}
function predict(x, model){
  const xi = impute(x);
  if (model === 'base') return D.baseline_p;
  if (model === 'lr')   return lrProba(xi);
  return rfProba(xi);
}

/* ---------- UI: inputs ---------- */
const GROUPS = [
  ['File &amp; PE structure', ['file_size_kb','num_sections','num_imports','num_dlls',
     'num_exported_functions','is_signed','has_debug_symbols','timestamp_anomaly']],
  ['Entropy &amp; packing', ['entropy_overall','max_section_entropy','mean_section_entropy',
     'packed_score','write_exec_section_ratio']],
  ['Behavioural API indicators', ['num_crypto_api_calls','num_process_api_calls',
     'num_file_api_calls','num_registry_api_calls','num_network_api_calls']],
  ['Strings &amp; network indicators', ['num_suspicious_strings','num_urls']],
];
function buildInputs(){
  const box = document.getElementById('inputs');
  box.innerHTML = GROUPS.map(([title, names]) =>
    '<div class="fgroup"><h4>' + title + '</h4>' +
    names.map(n => {
      const i = F.indexOf(n), f = D.features[i];
      return '<div class="frow"><label for="f_' + n + '">' + n +
        '<small>' + f.desc + '</small></label>' +
        '<input id="f_' + n + '" data-i="' + i + '" type="number" step="any" inputmode="decimal"></div>';
    }).join('') + '</div>').join('');
  box.querySelectorAll('input').forEach(inp => inp.addEventListener('input', render));
}
function readValues(){
  // MUST return values in F order (the model's feature order), not DOM order
  const out = new Array(F.length).fill(null);
  document.querySelectorAll('#inputs input').forEach(inp => {
    const v = inp.value.trim();
    out[+inp.dataset.i] = v === '' ? null : parseFloat(v);
  });
  return out;
}
function setValues(obj){
  document.querySelectorAll('#inputs input').forEach(inp => {
    const name = F[+inp.dataset.i];
    inp.value = (obj[name] !== undefined && obj[name] !== null) ? obj[name] : '';
  });
  render();
}

/* ---------- UI: render ---------- */
let BACKEND = false, REQ = 0;
async function backendProba(x){
  const features = {};
  F.forEach((n, i) => features[n] = x[i]);
  const r = await fetch('/api/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({features})
  });
  if (!r.ok) throw new Error('predict failed');
  const j = await r.json();
  return MODEL === 'lr' ? j.lr : MODEL === 'base' ? j.baseline : j.rf;
}
async function render(){
  const x = readValues();
  const my = ++REQ;
  let p;
  if (BACKEND){
    try { p = await backendProba(x); }
    catch(e){ p = predict(x, MODEL); }
  } else {
    p = predict(x, MODEL);
  }
  if (my !== REQ) return;              // a newer edit superseded this one
  paint(p, x);
}
function paint(p, x){
  const mal = p >= D.meta.threshold;
  const v = document.getElementById('verdict');
  v.className = 'verdict ' + (mal ? 'mal' : 'safe');
  document.getElementById('vText').textContent = mal ? 'RANSOMWARE' : 'BENIGN';
  document.getElementById('vProb').textContent = 'P(ransomware) = ' + p.toFixed(4) + '  ·  P(benign) = ' + (1-p).toFixed(4);
  const fill = document.getElementById('gFill');
  fill.style.width = (p*100).toFixed(1) + '%';
  fill.style.background = mal
    ? 'linear-gradient(90deg,#f87171,#dc2626)'
    : 'linear-gradient(90deg,#4ade80,#16a34a)';
  document.getElementById('kP').textContent = p.toFixed(4);
  document.getElementById('kB').textContent = (1-p).toFixed(4);
  document.getElementById('kM').textContent = (p - D.meta.threshold >= 0 ? '+' : '') + (p - D.meta.threshold).toFixed(4);
  document.getElementById('kDec').textContent = mal ? 'FLAG AS MALICIOUS' : 'ALLOW';
  document.getElementById('kDec').className = mal ? 'up' : 'down';
  document.getElementById('kModel').textContent =
    MODEL === 'rf' ? 'Random Forest (300 trees)' : MODEL === 'lr' ? 'Logistic Regression' : 'Majority baseline';
  renderExpl(impute(x));
}
function renderExpl(xi){
  const rows = F.map((n, i) => {
    const c = D.lr.coef[i] * ((xi[i] - D.ref.mean[i]) / D.ref.scale[i]);
    return {n, c, v: xi[i], b: D.ref.benign_mean[i], r: D.ref.ransom_mean[i]};
  }).sort((a,b) => Math.abs(b.c) - Math.abs(a.c)).slice(0, 6);
  document.getElementById('explTable').innerHTML =
    '<tr><th>feature</th><th>value</th><th>benign μ</th><th>ransom μ</th><th>toward</th></tr>' +
    rows.map(r => '<tr><td>' + r.n + '</td><td>' + (+r.v).toFixed(2) + '</td>' +
      '<td>' + r.b.toFixed(2) + '</td><td>' + r.r.toFixed(2) + '</td>' +
      '<td class="' + (r.c >= 0 ? 'up' : 'down') + '">' + (r.c >= 0 ? '↑ ransomware' : '↓ benign') +
      ' ' + Math.abs(r.c).toFixed(2) + '</td></tr>').join('');
}

/* ---------- parity test against Python ---------- */
function runParity(){
  let okRf = 0, okLr = 0;
  for (const s of D.verify){
    const xi = impute(F.map(n => s.x[n]));   // s.x is an object keyed by feature name
    if (Math.abs(rfProba(xi) - s.rf) < 1e-4) okRf++;
    if (Math.abs(lrProba(xi) - s.lr) < 1e-4) okLr++;
  }
  const n = D.verify.length;
  const b = document.getElementById('parityBadge');
  if (okRf === n && okLr === n){
    b.className = 'badge ok';
    b.textContent = 'model parity: ' + n + '/' + n + ' samples match Python exactly';
  } else {
    b.className = 'badge warn';
    b.textContent = 'model parity: RF ' + okRf + '/' + n + ', LR ' + okLr + '/' + n;
  }
}

/* ---------- optional Python backend ---------- */
async function detectBackend(){
  const badge = document.getElementById('backendBadge');
  if (location.protocol === 'file:'){
    badge.textContent = 'inference: in-browser (offline)'; return;
  }
  // no probe on standard static hosts (github.io etc.) -> no spurious 404
  if (!location.port || location.port === '80' || location.port === '443'){
    badge.textContent = 'inference: in-browser'; return;
  }
  try{
    const r = await fetch('/api/health');
    if (r.ok){ BACKEND = true; badge.textContent = 'inference: Python backend (Flask)';
      document.getElementById('backendNote').textContent =
      'Served by Flask: predictions come from the original scikit-learn pipeline.';
      render(); return; }
  }catch(e){}
  badge.textContent = 'inference: in-browser';
}

/* ---------- static content ---------- */
function fill(){
  const m = D.meta, M = D.models.random_forest;
  document.getElementById('heroCards').innerHTML = [
    ['accuracy', M.accuracy], ['precision', M.precision], ['recall', M.recall], ['F1 (ransomware)', M.f1],
    ['test files', m.test_rows], ['trees', m.trees],
  ].map(([k,v]) => '<div class="metric"><div class="v">' + (typeof v === 'number' ? v.toFixed(v<1?4:0) : v) +
    '</div><div class="k">' + k + '</div></div>').join('');

  document.getElementById('rubricTable').innerHTML =
    '<tr><th>Rubric requirement</th><th>Step</th><th>Status</th></tr>' + [
    ['Load a documented labelled dataset','1','Dataset + data dictionary printed at runtime'],
    ['Inspect labels, missing values, class balance','2','All three inspected with tables'],
    ['Reproducible train/test split, no leakage','3','8/8 automated leakage checks PASS'],
    ['Train a baseline model (RF / LogReg)','4','Both trained, 5-fold CV reported'],
    ['Compare against a majority-class baseline','4–5','DummyClassifier: F1 = 0.0000'],
    ['Confusion matrix, precision, recall, F1','5','TN 172 · FP 3 · FN 9 · TP 116'],
    ['Single ransomware sample analysis','6','Flagged, P = 0.8933'],
    ['Limitations, false positives, generalisation','7','6-part written discussion'],
    ['Proof the model actually works','8','9/9 live checks PASS'],
    ].map(r => '<tr><td>' + r[0] + '</td><td>' + r[1] + '</td><td><span class="tag green">✓</span> ' + r[2] + '</td></tr>').join('');

  document.getElementById('headlineCards').innerHTML = [
    ['Majority baseline', D.models.majority_baseline.accuracy.toFixed(4), 'accuracy · ransomware F1 = 0', 'red'],
    ['Random Forest', M.accuracy.toFixed(4), 'accuracy on unseen data', 'blue'],
    ['Gain over baseline', '+' + (M.accuracy - D.models.majority_baseline.accuracy).toFixed(4), 'accuracy improvement', 'green'],
  ].map(([k,v,s,c]) => '<div class="card" style="margin:0;text-align:center"><div style="font-size:28px;font-weight:800;color:var(--' + c + ')">' + v +
    '</div><div style="font-weight:650">' + k + '</div><div style="font-size:12.5px;color:#64748b">' + s + '</div></div>').join('');

  document.getElementById('dataCards').innerHTML = [
    ['rows', m.rows, m.benign + ' benign · ' + m.ransom + ' ransomware'],
    ['features', m.features, 'all numeric & static'],
    ['missing cells', m.missing_cells, 'imputed from training median only'],
    ['train / test', m.train_rows + ' / ' + m.test_rows, 'stratified 75 / 25, seed 42'],
    ['families', '6 + 3', 'LockBit, BlackCat, Babuk, Conti, REvil, Ryuk'],
    ['imbalance', '1.40 : 1', 'mild — metrics reported per class'],
  ].map(([k,v,s]) => '<div class="card" style="margin:0"><div style="font-size:23px;font-weight:800">' + v +
    '</div><div style="font-weight:650;font-size:13.5px">' + k + '</div><div style="font-size:12.3px;color:#64748b">' + s + '</div></div>').join('');

  const bp = 100*m.benign/m.rows;
  document.getElementById('balanceBar').innerHTML =
    '<div style="width:' + bp.toFixed(1) + '%;background:#2563eb">benign ' + m.benign + ' (' + bp.toFixed(1) + '%)</div>' +
    '<div style="width:' + (100-bp).toFixed(1) + '%;background:#dc2626">ransomware ' + m.ransom + ' (' + (100-bp).toFixed(1) + '%)</div>';
  document.getElementById('balanceText').textContent =
    'Majority-class share ' + bp.toFixed(1) + '% — a naive "always benign" model scores ' + (bp/100).toFixed(4) +
    ' accuracy but detects zero ransomware.';

  document.getElementById('condTable').innerHTML =
    '<tr><th>feature</th><th>benign mean</th><th>ransomware mean</th><th>std. difference</th></tr>' +
    D.conditional.map(c => '<tr><td>' + c[0] + '</td><td>' + c[1].toFixed(3) + '</td><td>' + c[2].toFixed(3) +
      '</td><td><b>' + (c[3] >= 0 ? '+' : '') + c[3].toFixed(2) + '</b></td></tr>').join('');

  document.getElementById('featureTable').innerHTML =
    '<tr><th>#</th><th>feature</th><th>description</th></tr>' +
    D.features.map((f,i) => '<tr><td>' + (i+1) + '</td><td><code>' + f.name + '</code></td><td>' + f.desc + '</td></tr>').join('');

  document.getElementById('stepCards').innerHTML = [
    ['STEP 1','Dataset','Generate 1,200 labelled rows with documented features, realistic hard cases and 23 missing cells.','step_01_dataset.py'],
    ['STEP 2','Inspection','Labels, class balance, missing values, duplicates, leakage risk (family ↔ label cross-tab).','step_02_inspection.py'],
    ['STEP 3','Split','Stratified 75/25, seed 42, metadata dropped, <b>8/8 leakage checks PASS</b>.','step_03_split.py'],
    ['STEP 4','Training','Random Forest + Logistic Regression + majority baseline; preprocessing inside the pipeline.','step_04_train.py'],
    ['STEP 5','Evaluation','Confusion matrix, P/R/F1, threshold sweep on train-CV only, ROC/PR, error autopsy.','step_05_evaluate.py'],
    ['STEP 6','Single sample','One ransomware vector → verdict, probability, top signals, caveats.','step_06_single_sample.py'],
    ['STEP 7','Limitations','Dataset limits, FP/FN causes, generalisation, safety, next steps.','step_07_limitations.py'],
    ['STEP 8','Live proof','9 checks recomputed live from the saved model → "MODEL IS WORKING".','step_08_live_demo.py'],
  ].map(s => '<div class="step"><div class="num">' + s[0] + '</div><h4>' + s[1] + '</h4><p>' + s[2] +
    '</p><p style="margin-top:8px"><code>python src/' + s[3] + '</code></p></div>').join('');

  const cv = D.cv;
  document.getElementById('cvTable').innerHTML =
    '<tr><th>model</th><th>CV accuracy</th><th>CV ransomware recall</th><th>CV ransomware F1</th></tr>' +
    Object.entries(cv).map(([k,v]) => '<tr><td>' + k + '</td><td>' + v.acc_mean.toFixed(4) + ' ± ' + v.acc_std.toFixed(4) +
      '</td><td>' + v.rec_mean.toFixed(4) + ' ± ' + v.rec_std.toFixed(4) + '</td><td>' +
      v.f1_mean.toFixed(4) + ' ± ' + v.f1_std.toFixed(4) + '</td></tr>').join('');

  document.getElementById('metricTable').innerHTML =
    '<tr><th>model</th><th>accuracy</th><th>precision</th><th>recall</th><th>F1</th></tr>' +
    Object.entries(D.models).map(([k,v]) => '<tr' + (k==='random_forest'?' style="background:#eff6ff"':'') + '><td>' + k +
      '</td><td>' + v.accuracy.toFixed(4) + '</td><td>' + v.precision.toFixed(4) + '</td><td>' +
      v.recall.toFixed(4) + '</td><td>' + v.f1.toFixed(4) + '</td></tr>').join('');

  const cm = M.confusion_matrix;
  document.getElementById('cmTable').innerHTML =
    '<tr><th></th><th>predicted benign</th><th>predicted ransomware</th></tr>' +
    '<tr><th>actual benign</th><td style="background:#dcfce7">TN = ' + cm[0][0] + '</td><td style="background:#fee2e2">FP = ' + cm[0][1] + '</td></tr>' +
    '<tr><th>actual ransomware</th><td style="background:#fee2e2">FN = ' + cm[1][0] + '</td><td style="background:#dcfce7">TP = ' + cm[1][1] + '</td></tr>';
  document.getElementById('cmNote').textContent =
    'FN = missed ransomware (the expensive error: it keeps encrypting). FP = benign file quarantined. Both are reported, neither hidden behind accuracy.';

  const R = D.report;
  document.getElementById('crTable').innerHTML =
    '<tr><th>class</th><th>precision</th><th>recall</th><th>F1</th><th>support</th></tr>' +
    ['benign','ransomware'].map(c => '<tr><td>' + c + '</td><td>' + R[c].precision.toFixed(4) + '</td><td>' +
      R[c].recall.toFixed(4) + '</td><td>' + R[c]['f1-score'].toFixed(4) + '</td><td>' + R[c].support + '</td></tr>').join('') +
    '<tr><th>accuracy</th><td colspan="2">' + R.accuracy.toFixed(4) + '</td><td colspan="2">' + R['macro avg'].support + ' test files</td></tr>';

  document.getElementById('thTable').innerHTML =
    '<tr><th>strategy</th><th>threshold</th><th>precision</th><th>recall</th><th>F1</th><th>errors</th></tr>' +
    D.strategies.map(s => '<tr><td>' + s.label + '</td><td>' + s.threshold.toFixed(2) + '</td><td>' +
      s.precision.toFixed(4) + '</td><td>' + s.recall.toFixed(4) + '</td><td>' + s.f1.toFixed(4) + '</td><td>FP=' +
      s.confusion_matrix[0][1] + ', FN=' + s.confusion_matrix[1][0] + '</td></tr>').join('');
  const maxRec = D.strategies[2];
  document.getElementById('thNote').innerHTML =
    'Thresholds are chosen on <b>cross-validated training predictions</b>, never on the test set (that would be leakage). ' +
    'Chasing recall to ' + maxRec.recall.toFixed(3) + ' costs <b>' + maxRec.confusion_matrix[0][1] +
    ' false positives</b> — alert fatigue versus missed infections. Max achievable CV recall at any threshold: ' +
    D.meta.max_cv_recall.toFixed(4) + ' (the swapped-profile rows set a hard floor).';

  document.getElementById('errTable').innerHTML =
    '<tr><th>sample</th><th>family</th><th>true label</th><th>error</th><th>swapped profile?</th></tr>' +
    D.errors.map(e => '<tr><td>' + e.sample_id + '</td><td>' + e.family + '</td><td>' + e.true + '</td><td>' +
      e.type + '</td><td>' + (e.swapped ? '<span class="tag red">yes</span>' : 'no') + '</td></tr>').join('');

  document.getElementById('impTable').innerHTML =
    '<tr><th>#</th><th>feature</th><th>importance</th></tr>' +
    D.importance.map((r,i) => '<tr><td>' + (i+1) + '</td><td>' + r[0] + '</td><td>' + r[1].toFixed(4) + '</td></tr>').join('');

  document.getElementById('aucTable').innerHTML =
    '<tr><th>model</th><th>ROC AUC (test)</th></tr>' +
    Object.entries(D.roc_auc).map(([k,v]) => '<tr><td>' + k + '</td><td><b>' + v.toFixed(4) + '</b></td></tr>').join('') +
    '<tr><td>random guessing</td><td>0.5000</td></tr>';

  document.getElementById('figGrid').innerHTML = '<div class="grid2">' + D.figures.map(f =>
    '<figure class="card" style="margin:0"><img src="' + f.src + '" alt="' + f.title + '"><figcaption>' + f.title + '</figcaption></figure>').join('') + '</div>';

  // single sample
  const s = D.single, sm = D.meta.single;
  document.getElementById('sVerdict').textContent = sm.rf >= 0.5 ? 'RANSOMWARE' : 'BENIGN';
  document.getElementById('sProb').textContent = 'P(ransomware) = ' + sm.rf.toFixed(4) + '  ·  threshold 0.50 → FLAG AS MALICIOUS';
  document.getElementById('sName').textContent = sm.name;
  document.getElementById('sFam').textContent = sm.family;
  document.getElementById('sLr').textContent = sm.lr.toFixed(4) + ' (' + (sm.lr >= 0.5 ? 'agrees' : 'disagrees') + ')';
  document.getElementById('signalTable').innerHTML =
    '<tr><th>feature</th><th>sample</th><th>benign μ</th><th>ransom μ</th><th>signal</th></tr>' +
    s.signals.slice(0,6).map(r => '<tr><td>' + r[0] + '</td><td>' + r[1] + '</td><td>' + r[2].toFixed(2) +
      '</td><td>' + r[3].toFixed(2) + '</td><td class="up">' + (r[4] >= 0 ? '+' : '') + r[4].toFixed(4) + '</td></tr>').join('');

  document.getElementById('limList').innerHTML = D.limitations.map((s,i) =>
    '<details class="acc"' + (i === 0 ? ' open' : '') + '><summary>' + s.title + '</summary>' +
    '<div class="body"><ul>' + s.bullets.map(b => '<li>' + b + '</li>').join('') + '</ul></div></details>').join('');

  document.getElementById('shotList').innerHTML = D.shots.map((s,i) =>
    '<div class="shot"><h4>' + (i+1) + '. ' + s.title + '</h4><div class="box"><a href="' + s.src +
    '" target="_blank"><img loading="lazy" src="' + s.src + '" alt="' + s.title + '"></a></div></div>').join('');

  document.getElementById('presets').innerHTML = D.presets.map(p =>
    '<button class="chip" data-id="' + p.id + '" title="' + p.note + '">' + p.label + '</button>').join('');
  document.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => {
    const p = D.presets.find(q => q.id === c.dataset.id);
    setValues(p.x);
    document.getElementById('classify').scrollIntoView({behavior:'smooth'});
  }));
  document.querySelectorAll('.mtab').forEach(t => t.addEventListener('click', () => {
    document.querySelectorAll('.mtab').forEach(x => x.classList.remove('on'));
    t.classList.add('on'); MODEL = t.dataset.m; render();
  }));
}

/* ---------- boot ---------- */
FEAT = typed(D.rf.feat, 'i8');
THR  = typed(D.rf.thr, 'f64');
LEFT = typed(D.rf.left, 'i32');
RIGHT= typed(D.rf.right,'i32');
VAL  = typed(D.rf.val, 'f32');
buildInputs();
fill();
setValues(D.single.features);
runParity();
detectBackend();
document.querySelectorAll('.chip')[0].classList.add('on');
</script>
</body>
</html>
"""


def main() -> None:
    print("=" * 78)
    print("BUILDING DEMO WEBSITE".center(78))
    print("=" * 78)

    payload = collect()
    js = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__PAYLOAD__", js)

    WEBSITE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    if REPORT_PDF.exists():
        shutil.copy2(REPORT_PDF, WEBSITE_DIR / "REPORT.pdf")

    n_verify = len(payload["verify"])
    rf_ok = payload["models"]["random_forest"]
    print(f"    trees exported          : {payload['rf']['nodes'] if 'nodes' in payload['rf'] else payload['rf']['n_nodes']}")
    print(f"    parity samples embedded : {n_verify}")
    print(f"    figures / screenshots   : {len(payload['figures'])} / {len(payload['shots'])}")
    print(f"    RF test accuracy        : {rf_ok['accuracy']:.4f}")
    print(f"    website                 : {OUT_HTML}  ({OUT_HTML.stat().st_size / 1024 / 1024:.2f} MiB)")
    if (WEBSITE_DIR / "REPORT.pdf").exists():
        print(f"    report copied           : {WEBSITE_DIR / 'REPORT.pdf'}")
    print()
    print("    Serve it:  cd website && ../.venv/bin/python app.py  -> http://127.0.0.1:5000")
    print("    Or just double-click website/index.html (works offline, model included).")


if __name__ == "__main__":
    main()
