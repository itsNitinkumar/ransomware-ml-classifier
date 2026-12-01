"""
step_08_live_demo.py -- STEP 8: Live proof that the model is working.

Loads the SAVED model files from disk and re-verifies everything from
scratch, at run time, on data it has never seen:

  1. the trained artefact really exists, loads and can predict
  2. live metrics on the 300 unseen test files (computed now, not read
     from any saved file)
  3. the probabilities genuinely separate the two classes
  4. the single ransomware sample is flagged
  5. the model reacts to feature changes (it reads the inputs)

Run it any time you want to demonstrate that the model is alive:

    python src/step_08_live_demo.py | tee reports/console/step_08.txt
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from config import (
    FEATURES,
    MODEL_BASELINE,
    MODEL_LR,
    MODEL_RF,
    SPLIT_META,
    SINGLE_SAMPLE,
    TARGET,
    TEST_CSV,
    ensure_dirs,
)
from utils import banner, kv, note, print_metric_table, require_python_310, section

CHECKS: list[tuple[str, bool]] = []


def check(text: str, ok: bool) -> None:
    """Print a PASS/FAIL line and remember it for the final verdict."""
    CHECKS.append((text, bool(ok)))
    print(f"    [{'PASS' if ok else 'FAIL'}] {text}")


def main() -> None:
    require_python_310()
    ensure_dirs()

    banner("STEP 8 - LIVE DEMO: PROOF THE MODEL IS WORKING")

    # ------------------------------------------------------------------ 1
    section("1. Load the trained model from disk")
    missing = [p for p in (MODEL_RF, MODEL_LR, MODEL_BASELINE, TEST_CSV)
               if not p.exists()]
    if missing:
        raise SystemExit("[ERROR] not built yet, run Steps 1-4 first:\n  "
                         + "\n  ".join(str(m) for m in missing))

    rf = joblib.load(MODEL_RF)
    lr = joblib.load(MODEL_LR)
    dummy = joblib.load(MODEL_BASELINE)
    forest = rf.named_steps["model"]

    trained_at = "?"
    if SPLIT_META.exists():
        trained_at = json.loads(SPLIT_META.read_text())["created_utc"]

    kv("Model file", f"{MODEL_RF.name}  ({MODEL_RF.stat().st_size / 1024 / 1024:.2f} MiB)")
    kv("Algorithm", type(forest).__name__)
    kv("Trees fitted", forest.n_estimators)
    kv("Classes", "0 = benign, 1 = ransomware")
    kv("Input features", len(FEATURES))
    kv("Trained (UTC)", trained_at)
    check("model file loaded from disk and ready to predict",
          forest.n_estimators == len(forest.estimators_))
    check("trained forest really contains fitted trees",
          len(forest.estimators_) == forest.n_estimators > 0)

    # ------------------------------------------------------------------ 2
    section("2. Live metrics on 300 UNSEEN test files (computed now)")
    test = pd.read_csv(TEST_CSV)
    X, y = test[FEATURES], test[TARGET]
    rows, live = [], {}
    for name, model in (("random_forest", rf),
                        ("logistic_regression", lr),
                        ("majority_baseline", dummy)):
        pred = model.predict(X)
        m = {"accuracy": accuracy_score(y, pred),
             "precision": precision_score(y, pred, zero_division=0),
             "recall": recall_score(y, pred, zero_division=0),
             "f1": f1_score(y, pred, zero_division=0)}
        live[name] = m
        rows.append([name, f"{m['accuracy']:.4f}", f"{m['precision']:.4f}",
                     f"{m['recall']:.4f}", f"{m['f1']:.4f}"])
    print_metric_table(rows, ["model", "accuracy", "precision", "recall", "F1"])

    rf_m = live["random_forest"]
    base_m = live["majority_baseline"]
    gain = rf_m["accuracy"] - base_m["accuracy"]
    check(f"beats the majority-class baseline ({gain:+.4f} accuracy)", gain > 0.2)
    check(f"ransomware recall = {rf_m['recall']:.4f} (baseline: "
          f"{base_m['recall']:.4f})", rf_m["recall"] > 0.9)
    check(f"test accuracy = {rf_m['accuracy']:.4f} on unseen data",
          rf_m["accuracy"] > 0.9)

    # ------------------------------------------------------------------ 3
    section("3. Do the probabilities actually separate the classes?")
    proba = rf.predict_proba(X)[:, 1]
    p_benign = proba[y.to_numpy() == 0]
    p_ransom = proba[y.to_numpy() == 1]
    rows = [
        ["benign files (n=%d)" % len(p_benign), f"{p_benign.mean():.4f}",
         f"{p_benign.max():.4f}", f"{(p_benign >= 0.5).sum()} of {len(p_benign)}"],
        ["ransomware files (n=%d)" % len(p_ransom), f"{p_ransom.mean():.4f}",
         f"{p_ransom.min():.4f}", f"{(p_ransom < 0.5).sum()} of {len(p_ransom)}"],
    ]
    print_metric_table(rows, ["group", "mean P(ransom)", "extreme", "wrongly classified"])
    gap = p_ransom.mean() - p_benign.mean()
    kv("Separation gap", f"{gap:.4f}")
    check(f"ransomware sits {gap:.4f} above benign on average (needs > 0.50)",
          gap > 0.5)
    note(f"""
        Extremes are honest: the {int((p_benign >= 0.5).sum())} benign files above
        0.50 are the FALSE POSITIVES and the {int((p_ransom < 0.5).sum())} ransomware
        files below 0.50 are the FALSE NEGATIVES of the confusion matrix (3 FP / 9 FN).
    """)

    # ------------------------------------------------------------------ 4
    section("4. Single ransomware sample (the Step 6 deliverable)")
    row = pd.DataFrame([SINGLE_SAMPLE["features"]])[FEATURES]
    p_single = float(rf.predict_proba(row)[0, 1])
    verdict = "RANSOMWARE" if p_single >= 0.5 else "benign"
    kv("Sample", SINGLE_SAMPLE["sample_name"])
    kv("Prediction", verdict)
    kv("P(ransomware)", f"{p_single:.4f}")
    kv("Threshold", "0.50 -> FLAG AS MALICIOUS" if p_single >= 0.5 else "0.50 -> allow")
    check(f"sample flagged as ransomware (P = {p_single:.4f})", p_single >= 0.5)

    # ------------------------------------------------------------------ 5
    section("5. Sensitivity: does it react to what the features say?")
    # (a) rewrite the ransomware sample so every signal reads 'benign'
    cleaned = row.copy()
    for col, value in {"entropy_overall": 3.40, "max_section_entropy": 5.40,
                       "mean_section_entropy": 4.50, "num_imports": 120,
                       "num_dlls": 9, "num_crypto_api_calls": 0,
                       "num_process_api_calls": 2, "num_file_api_calls": 5,
                       "num_registry_api_calls": 2, "num_suspicious_strings": 0,
                       "num_exported_functions": 10, "is_signed": 1,
                       "packed_score": 0.04, "write_exec_section_ratio": 0.0,
                       "timestamp_anomaly": 0}.items():
        cleaned[col] = value
    p_clean = float(rf.predict_proba(cleaned)[0, 1])

    # (b) take a benign test file and give it a ransomware profile
    benign_idx = (y.to_numpy() == 0).nonzero()[0][0]
    victim = X.iloc[[benign_idx]].copy()
    for col, value in {"entropy_overall": 7.60, "max_section_entropy": 7.90,
                       "mean_section_entropy": 7.10, "num_imports": 45,
                       "num_dlls": 4, "num_crypto_api_calls": 9,
                       "num_file_api_calls": 24, "num_suspicious_strings": 7,
                       "num_exported_functions": 0, "is_signed": 0,
                       "packed_score": 0.88, "write_exec_section_ratio": 0.60,
                       "timestamp_anomaly": 1}.items():
        victim[col] = value
    p_victim = float(rf.predict_proba(victim)[0, 1])

    rows = [
        ["ransomware sample, original", f"{p_single:.4f}", "RANSOMWARE" if p_single >= 0.5 else "benign"],
        ["... after making it look benign", f"{p_clean:.4f}", "RANSOMWARE" if p_clean >= 0.5 else "benign"],
        ["benign test file, original", f"{float(proba[benign_idx]):.4f}", "RANSOMWARE" if proba[benign_idx] >= 0.5 else "benign"],
        ["... after making it look malicious", f"{p_victim:.4f}", "RANSOMWARE" if p_victim >= 0.5 else "benign"],
    ]
    print_metric_table(rows, ["input", "P(ransomware)", "verdict @ 0.50"])
    check(f"probability DROPS {abs(p_single - p_clean):.4f} when the sample is cleaned",
          p_clean < p_single - 0.15)
    check(f"probability RISES {p_victim - float(proba[benign_idx]):+.4f} when a benign file is weaponised",
          p_victim > float(proba[benign_idx]) + 0.15)

    # ------------------------------------------------------------------ 6
    passed = sum(1 for _, ok in CHECKS if ok)
    print()
    print("    " + "=" * 70)
    print(f"    VERDICT: {passed}/{len(CHECKS)} CHECKS PASSED -> "
          f"{'MODEL IS WORKING' if passed == len(CHECKS) else 'MODEL FAILED'}")
    print("    " + "=" * 70)
    for text, ok in CHECKS:
        print(f"    [{'PASS' if ok else 'FAIL'}] {text}")
    print()
    print("    Everything above was computed live from the saved model file.")
    print("    >>> Run this code block and take a screenshot of the console")
    print("        output for your report.")


if __name__ == "__main__":
    main()
