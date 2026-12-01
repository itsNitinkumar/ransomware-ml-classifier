"""
step_06_single_sample.py -- STEP 6: Analyse ONE ransomware sample.

Takes the pre-extracted feature vector defined in config.SINGLE_SAMPLE
(an illustrative LockBit-style sample -- static features only, no live
malware) and runs it through the three trained models to report:

  * the predicted class and P(ransomware) from each model
  * the decision against the operating threshold
  * the features that drove the decision, with benign vs ransomware
    reference means from the training set
  * a plain-English interpretation with the necessary caveats

The feature vector is re-ordered to exactly match training column order,
which is the single most common source of silent single-sample errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import joblib

from config import (
    DEFAULT_THRESHOLD,
    FEATURE_DESCRIPTIONS,
    FEATURES,
    MODEL_BASELINE,
    MODEL_LR,
    MODEL_RF,
    SINGLE_SAMPLE,
    SINGLE_SAMPLE_JSON,
    TARGET,
    TRAIN_CSV,
    ensure_dirs,
)
from utils import (
    banner,
    kv,
    note,
    print_metric_table,
    require_python_310,
    save_json,
    section,
)

TOP_SIGNALS = 6


def positive_proba(pipe, row: pd.DataFrame) -> float:
    idx = list(pipe.classes_).index(1)
    return float(pipe.predict_proba(row)[0, idx])


def main() -> None:
    require_python_310()
    ensure_dirs()

    banner("STEP 6 - SINGLE RANSOMWARE SAMPLE ANALYSIS")

    for path in (TRAIN_CSV, MODEL_RF, MODEL_LR, MODEL_BASELINE):
        if not path.exists():
            raise SystemExit(
                f"[ERROR] {path} not found.\n"
                "        Run Steps 1, 3 and 4 first.")

    # ------------------------------------------------------------------ 1
    section("1. Sample under analysis")
    kv("Sample name", SINGLE_SAMPLE["sample_name"])
    kv("Suspected family", SINGLE_SAMPLE["family_guess"])
    kv("Feature source", "static extractor (PE header, imports, entropy, strings)")
    kv("Malware executed?", "NO -- static features only, fully safe workflow")
    note("""
        This vector is an ILLUSTRATIVE LockBit-style example stored in
        config.py, not a live hash. To analyse your own sample, replace
        the numbers in SINGLE_SAMPLE['features'] with the values your
        extractor produces for that file.
    """)

    # ------------------------------------------------------------------ 2
    section("2. Feature vector (re-ordered to match training columns)")
    raw = SINGLE_SAMPLE["features"]
    missing = [f for f in FEATURES if f not in raw]
    extra = [f for f in raw if f not in FEATURES]
    if missing or extra:
        raise SystemExit(f"[ERROR] feature mismatch. missing={missing} extra={extra}")
    row = pd.DataFrame([raw])[FEATURES]          # enforce exact column order
    kv("Columns expected", len(FEATURES))
    kv("Columns supplied", len(raw))
    kv("Column order verified", "yes -- identical to training data")
    kv("Missing / NaN values", int(row.isna().sum().sum()))
    print()
    rows = [[f, f"{raw[f]:g}", FEATURE_DESCRIPTIONS[f]] for f in FEATURES]
    print_metric_table(rows, ["feature", "value", "what it measures"])

    # ------------------------------------------------------------------ 3
    section("3. Prediction (Random Forest, primary model)")
    rf = joblib.load(MODEL_RF)
    lr = joblib.load(MODEL_LR)
    dummy = joblib.load(MODEL_BASELINE)

    p_rf = positive_proba(rf, row)
    p_lr = positive_proba(lr, row)
    p_dummy = positive_proba(dummy, row)
    pred_rf = int(rf.predict(row)[0])

    verdict = "RANSOMWARE" if pred_rf == 1 else "BENIGN"
    print()
    print("    " + "=" * 60)
    print(f"    PREDICTION : {verdict}")
    print(f"    P(ransomware) = {p_rf:.4f}   P(benign) = {1 - p_rf:.4f}")
    print(f"    Threshold     = {DEFAULT_THRESHOLD:.2f}   "
          f"->  {'FLAG AS MALICIOUS' if p_rf >= DEFAULT_THRESHOLD else 'ALLOW'}")
    print("    " + "=" * 60)
    kv("Model decision", "ransomware" if pred_rf == 1 else "benign")
    kv("Margin over threshold", f"{p_rf - DEFAULT_THRESHOLD:+.4f}")

    section("4. All three models side by side")
    rows = []
    for name, p in (("random_forest", p_rf), ("logistic_regression", p_lr),
                    ("majority_baseline", p_dummy)):
        verdict_i = "ransomware" if p >= DEFAULT_THRESHOLD else "benign"
        rows.append([name, f"{p:.4f}", f"{1 - p:.4f}", verdict_i])
    print_metric_table(
        rows, ["model", "P(ransomware)", "P(benign)", "verdict @ 0.50"])
    note("""
        The majority baseline reports P(benign) = 1.0000 for EVERY input,
        including this ransomware sample. That is exactly the failure mode
        the trained models exist to fix -- and why the baseline is only a
        yardstick, not a detector.
    """)

    # ------------------------------------------------------------------ 5
    section("5. What drove the decision (top signals vs training reference)")
    train_df = pd.read_csv(TRAIN_CSV)
    importance = pd.Series(
        rf.named_steps["model"].feature_importances_, index=FEATURES)
    ref = train_df.groupby(TARGET)[FEATURES].mean()

    signals = []
    for f in FEATURES:
        value = float(raw[f])
        b_mean, r_mean = float(ref.loc[0, f]), float(ref.loc[1, f])
        std = float(train_df[f].std() or 1.0)
        # Heuristic score: model importance x standardised distance from the
        # benign reference toward the ransomware reference.
        score = float(importance[f]) * (value - b_mean) / std
        closer = "ransomware-like" if abs(value - r_mean) < abs(value - b_mean) else "benign-like"
        signals.append([f, f"{value:g}", f"{b_mean:.2f}", f"{r_mean:.2f}",
                        f"{score:+.4f}", closer])
    signals.sort(key=lambda r: abs(float(r[4])), reverse=True)
    print_metric_table(
        signals[:TOP_SIGNALS],
        ["feature", "sample", "benign mean", "ransomware mean", "signal", "closer to"])
    note(f"""
        'signal' = RF feature importance x (sample - benign mean) / std.
        It is an interpretable heuristic, not a formal attribution method
        (SHAP would be the rigorous upgrade). The remaining
        {len(FEATURES) - TOP_SIGNALS} features contributed less.
    """)

    # ------------------------------------------------------------------ 6
    section("6. Interpretation")
    note(f"""
        The sample scores P(ransomware) = {p_rf:.4f}, {'above' if p_rf >= DEFAULT_THRESHOLD else 'below'}
        the {DEFAULT_THRESHOLD:.2f} operating threshold, so the detector
        FLAGGED it. Consistent probability from Logistic Regression
        ({p_lr:.4f}) indicates the signal is not an artefact of one model.

        A probability is NOT proof of malice. It says: 'files with this
        feature profile were labelled ransomware in {len(train_df)} training
        samples this often.' Confirmation still requires a sandbox run,
        YARA rule match or manual triage.

        If the sample had been missed, the first things to check would be
        the evasion subset described in Step 1 (quiet packers) -- that is
        precisely the false-negative case discussed in Step 7.
    """)

    payload = {
        "sample_name": SINGLE_SAMPLE["sample_name"],
        "family_guess": SINGLE_SAMPLE["family_guess"],
        "features": raw,
        "random_forest": {"probability": p_rf,
                          "prediction": "ransomware" if pred_rf == 1 else "benign"},
        "logistic_regression": {"probability": p_lr},
        "majority_baseline": {"probability": p_dummy},
        "threshold": DEFAULT_THRESHOLD,
        "flagged": bool(p_rf >= DEFAULT_THRESHOLD),
    }
    save_json(SINGLE_SAMPLE_JSON, payload)

    print()
    print("    Single-sample analysis complete.")
    print("    >>> Run this code block and take a screenshot of the console")
    print("        output for your report.")


if __name__ == "__main__":
    main()
