"""
step_05_evaluate.py -- STEP 5: Evaluation on the held-out test set.

Produces everything the rubric requires:
  * confusion matrix (counts + rates, printed and saved as a figure)
  * precision, recall and F1 for both classes
  * a direct comparison against the majority-class baseline
  * ROC / precision-recall curves
  * a threshold sweep -- the threshold is chosen from CROSS-VALIDATED
    training predictions, never from the test set (keeps Step 3's
    no-leakage guarantee intact)

Results are written to reports/metrics.json for the final report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import matplotlib.pyplot as plt

from config import (
    DEFAULT_THRESHOLD,
    FEATURES,
    METRICS_JSON,
    MODEL_BASELINE,
    MODEL_LR,
    MODEL_RF,
    SEED,
    TARGET,
    TEST_CSV,
    TRAIN_CSV,
    ensure_dirs,
)
from utils import (
    banner,
    kv,
    note,
    print_metric_table,
    require_python_310,
    save_fig,
    save_json,
    section,
)

CV_FOLDS = 5
CLASS_NAMES = ["benign (0)", "ransomware (1)"]


def positive_proba(pipe, X) -> np.ndarray:
    """P(label = 1) for a fitted binary pipeline."""
    idx = list(pipe.classes_).index(1)
    return pipe.predict_proba(X)[:, idx]


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def main() -> None:
    require_python_310()
    ensure_dirs()

    banner("STEP 5 - EVALUATION: CONFUSION MATRIX, PRECISION, RECALL, F1")

    for path in (TRAIN_CSV, TEST_CSV, MODEL_RF, MODEL_LR, MODEL_BASELINE):
        if not path.exists():
            raise SystemExit(
                f"[ERROR] {path} not found.\n"
                "        Run Step 1 -> Step 3 -> Step 4 first.")

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    rf = joblib.load(MODEL_RF)
    lr = joblib.load(MODEL_LR)
    dummy = joblib.load(MODEL_BASELINE)
    models = {"random_forest": rf, "logistic_regression": lr,
              "majority_baseline": dummy}

    kv("Test samples", len(y_test))
    kv("Operating threshold", DEFAULT_THRESHOLD)

    # ------------------------------------------------------------------ 1
    section("1. Confusion matrix -- Random Forest on the test set")
    rf_pred = rf.predict(X_test)
    cm = confusion_matrix(y_test, rf_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    rows = [
        ["benign (0)", "predicted benign", "predicted ransomware"],
        ["actual benign", f"TN = {tn}", f"FP = {fp}"],
        ["actual ransomware", f"FN = {fn}", f"TP = {tp}"],
    ]
    print("\n    " + rows[0][0].ljust(22) + rows[0][1].ljust(24) + rows[0][2])
    print("    " + "-" * 66)
    for r in rows[1:]:
        print("    " + r[0].ljust(22) + r[1].ljust(24) + r[2])
    print()
    kv("True positives (ransomware caught)", int(tp))
    kv("False negatives (ransomware MISSED)", int(fn))
    kv("False positives (benign flagged)", int(fp))
    kv("True negatives (benign accepted)", int(tn))
    note("""
        For ransomware the expensive error is FN (a missed infection that
        keeps encrypting), while FP means a harmless file was quarantined.
        Both are reported; neither is hidden behind accuracy.
    """)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Random Forest -- confusion matrix (test set)")
    save_fig(fig, "confusion_matrix_rf.png")

    # ------------------------------------------------------------------ 2
    section("2. Error autopsy -- what are the rows we got wrong?")
    wrong_mask = rf_pred != y_test.to_numpy()
    wrong = test_df.loc[wrong_mask, ["sample_id", "family", TARGET, "evasion_flag"]]
    if wrong.empty:
        print("    [OK] No errors on the test set.")
        fp_rows = fn_rows = wrong
    else:
        rows = [[r["sample_id"], r["family"],
                 "ransomware" if r[TARGET] == 1 else "benign",
                 "FP (benign flagged)" if r[TARGET] == 0 else "FN (ransomware missed)",
                 "yes" if r["evasion_flag"] == 1 else "no"]
                for _, r in wrong.iterrows()]
        print_metric_table(rows, ["sample_id", "family", "true label",
                                  "error type", "swapped profile?"])
        fp_rows = wrong[wrong[TARGET] == 0]
        fn_rows = wrong[wrong[TARGET] == 1]

    note("""
        'swapped profile?' refers to the evasion_flag set in Step 1: rows
        whose static profile was deliberately given to the OTHER class
        (quiet ransomware, loud benign). The flag is report-only metadata
        and was dropped before training, so this attribution is an honest
        post-hoc diagnosis, not something the model could have used.
    """)
    kv("False positives that were 'loud benign' rows",
       f"{int(fp_rows['evasion_flag'].sum())} of {len(fp_rows)}")
    kv("False negatives that were 'quiet ransomware' rows",
       f"{int(fn_rows['evasion_flag'].sum())} of {len(fn_rows)}")

    # ------------------------------------------------------------------ 3
    section("3. Precision / Recall / F1 per model (test set, threshold = 0.50)")
    rows, payload_models = [], {}
    for name, model in models.items():
        if name == "majority_baseline":
            pred = model.predict(X_test)
            m = {
                "accuracy": float(accuracy_score(y_test, pred)),
                "precision": float(precision_score(y_test, pred, zero_division=0)),
                "recall": float(recall_score(y_test, pred, zero_division=0)),
                "f1": float(f1_score(y_test, pred, zero_division=0)),
                "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
            }
        else:
            m = metrics_at(y_test, positive_proba(model, X_test), DEFAULT_THRESHOLD)
        payload_models[name] = m
        rows.append([name, f"{m['accuracy']:.4f}", f"{m['precision']:.4f}",
                     f"{m['recall']:.4f}", f"{m['f1']:.4f}"])
    print_metric_table(
        rows, ["model", "accuracy", "precision", "recall", "F1"])

    note("""
        Majority baseline: precision/recall/F1 for ransomware are 0.0000
        because it never predicts ransomware -- it only accumulates true
        negatives and false negatives. A trained model must clear that bar.
    """)

    section("4. Detailed classification report -- Random Forest")
    print(classification_report(y_test, rf_pred,
                                target_names=["benign", "ransomware"],
                                digits=4, zero_division=0))

    # ------------------------------------------------------------------ 4
    section("5. Threshold sweep (chosen on cross-validated TRAIN predictions)")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    oof_proba = cross_val_predict(rf, X_train, y_train, cv=cv,
                                  method="predict_proba", n_jobs=-1)[:, 1]
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    sweep = []
    for t in thresholds:
        sweep.append(metrics_at(y_train, oof_proba, t))
    rows = [[f"{s['threshold']:.2f}", f"{s['precision']:.4f}",
             f"{s['recall']:.4f}", f"{s['f1']:.4f}"] for s in sweep]
    print_metric_table(rows, ["threshold", "precision", "recall", "F1"])

    best_f1 = max(sweep, key=lambda s: s["f1"])
    # Recall-oriented choice. Note that the swapped-profile rows make a
    # recall of 0.98 unreachable even at threshold 0.05 -- when that happens
    # we take the best achievable recall instead of pretending otherwise.
    recall_target = [s for s in sweep if s["recall"] >= 0.98]
    if recall_target:
        best_recall = max(recall_target, key=lambda s: s["precision"])
        recall_label = "recall >= 0.98"
    else:
        top_recall = max(s["recall"] for s in sweep)
        best_recall = max((s for s in sweep if s["recall"] >= top_recall - 1e-9),
                          key=lambda s: s["precision"])
        recall_label = "max achievable recall"
    max_recall_seen = max(s["recall"] for s in sweep)

    kv("Threshold maximising F1 (train CV)", f"{best_f1['threshold']:.2f}")
    kv(f"Recall-oriented threshold ({recall_label})",
       f"{best_recall['threshold']:.2f}")
    kv("Max CV recall achievable at any threshold", f"{max_recall_seen:.4f}")
    kv("Reported operating threshold", f"{DEFAULT_THRESHOLD:.2f}")
    note("""
        The threshold is tuned on out-of-fold TRAINING predictions only,
        then frozen and applied to the test set. Tuning it on the test set
        would be leakage. The default 0.50 stays the primary operating
        point; the alternatives below are what a SOC would weigh.
    """)

    test_proba_rf = positive_proba(rf, X_test)
    alt_rows = []
    for label, t in (("default", DEFAULT_THRESHOLD),
                     ("best F1", best_f1["threshold"]),
                     (recall_label, best_recall["threshold"])):
        m = metrics_at(y_test, test_proba_rf, t)
        c = m["confusion_matrix"]
        alt_rows.append([label, f"{t:.2f}", f"{m['precision']:.4f}",
                         f"{m['recall']:.4f}", f"{m['f1']:.4f}",
                         f"FP={c[0][1]}, FN={c[1][0]}"])
    print()
    print_metric_table(alt_rows, ["strategy", "threshold", "precision", "recall", "F1", "errors"])

    # ------------------------------------------------------------------ 5
    section("6. ROC and Precision-Recall curves (test set)")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, model in (("random_forest", rf), ("logistic_regression", lr)):
        p = positive_proba(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
        axes[1].plot(rec, prec,
                     label=f"{name} (AP={average_precision_score(y_test, p):.3f})")
    base = float(y_test.mean())
    axes[0].plot([0, 1], [0, 1], "k--", label="random guessing")
    axes[0].set_title("ROC curve (test set)")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].axhline(base, color="k", ls="--",
                    label=f"baseline = {base:.3f} ransomware share")
    axes[1].set_title("Precision-Recall curve (test set)")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    save_fig(fig, "roc_pr_curves.png")

    # comparison bar chart
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(3)
    width = 0.25
    for i, (metric, label) in enumerate((("precision", "precision"),
                                         ("recall", "recall"),
                                         ("f1", "F1"))):
        vals = [payload_models[m][metric] for m in payload_models]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, list(payload_models))
    ax.set_ylim(0, 1.12)
    ax.set_title("Model comparison on the test set (ransomware = positive class)")
    ax.set_ylabel("score")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "model_comparison.png")

    # ------------------------------------------------------------------ 6
    section("7. Persist metrics for the report")
    payload = {
        "test_samples": int(len(y_test)),
        "seed": SEED,
        "default_threshold": DEFAULT_THRESHOLD,
        "chosen_thresholds": {
            "best_f1": best_f1["threshold"],
            "recall_oriented": best_recall["threshold"],
            "selection_data": "5-fold out-of-fold predictions on the TRAINING split",
        },
        "models": payload_models,
        "random_forest_report": classification_report(
            y_test, rf_pred, target_names=["benign", "ransomware"],
            digits=4, zero_division=0, output_dict=True),
        "roc_auc": {
            "random_forest": float(roc_auc_score(y_test, test_proba_rf)),
            "logistic_regression": float(
                roc_auc_score(y_test, positive_proba(lr, X_test))),
        },
        "error_autopsy": {
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "fp_with_swapped_profile": int(fp_rows["evasion_flag"].sum()),
            "fn_with_swapped_profile": int(fn_rows["evasion_flag"].sum()),
        },
    }
    save_json(METRICS_JSON, payload)

    print()
    print(f"    False positives: {int(fp)} benign files flagged | "
          f"False negatives: {int(fn)} ransomware files missed")
    print("    >>> Run this code block and take a screenshot of the console")
    print("        output for your report (also save the 4 PNG figures).")


if __name__ == "__main__":
    main()
