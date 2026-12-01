"""
step_04_train.py -- STEP 4: Train the baseline models.

Three predictors are fitted on the SAME training split:

  1. Random Forest        -- strong non-linear baseline (rubric allows RF)
  2. Logistic Regression  -- linear, fully interpretable baseline
  3. Majority baseline    -- DummyClassifier that always predicts the most
                             frequent class; the yardstick every real model
                             must beat

Preprocessing lives INSIDE each Pipeline (SimpleImputer -> optional
StandardScaler -> classifier), so all statistics are learned from the
training split only. Models are cross-validated on the training split
and then saved for Steps 5 and 6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

from config import (
    FEATURES,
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
    section,
)

import matplotlib.pyplot as plt

CV_FOLDS = 5


def build_pipelines() -> dict[str, Pipeline]:
    """Return the three estimators, each with leakage-safe preprocessing."""
    return {
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),   # fit on train only
            ("model", RandomForestClassifier(
                n_estimators=300,
                random_state=SEED,
                class_weight="balanced",     # mild correction for class imbalance
                n_jobs=-1,
            )),
        ]),
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),    # fit on train only
            ("model", LogisticRegression(
                max_iter=2000,
                random_state=SEED,
                class_weight="balanced",
            )),
        ]),
        "majority_baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="most_frequent",
                                      random_state=SEED)),
        ]),
    }


def main() -> None:
    require_python_310()
    ensure_dirs()

    banner("STEP 4 - MODEL TRAINING (RANDOM FOREST vs LOGISTIC REGRESSION vs BASELINE)")

    for path in (TRAIN_CSV, TEST_CSV):
        if not path.exists():
            raise SystemExit(
                f"[ERROR] {path} not found.\n"
                "        Run Step 3 first:  python3 src/step_03_split.py")

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    kv("Training samples", len(X_train))
    kv("Test samples", len(X_test))
    kv("Features", len(FEATURES))
    kv("Preprocessing", "SimpleImputer(median) [+ StandardScaler for LR], inside Pipeline")
    kv("Cross-validation", f"{CV_FOLDS}-fold stratified, seed {SEED}")

    # ------------------------------------------------------------------ 1
    section("1. What each model is, and what it must beat")
    note("""
        MAJORITY-CLASS BASELINE (conceptual comparison):
          The simplest possible "model": it ignores every feature and
          always outputs the most frequent training label (benign).
          Expected accuracy  = share of the majority class (about 58%).
          Ransomware recall   = 0 -- it never flags a single ransomware.
          Ransomware F1       = 0.

        A trained model is only useful if it beats that baseline on the
        minority class (recall/F1 for ransomware), not merely on accuracy.
        This is why Step 5 reports precision, recall and F1 per class.
    """)

    # ------------------------------------------------------------------ 2
    section("2. Training + cross-validation on the training split")
    pipelines = build_pipelines()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scoring = {"accuracy": "accuracy", "recall": "recall", "f1": "f1"}

    results = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        results[name] = pipe

        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                   scoring=scoring, n_jobs=-1)
        train_acc = pipe.score(X_train, y_train)
        test_acc = pipe.score(X_test, y_test)
        results[name] = {"pipeline": pipe,
                         "cv": cv_scores,
                         "train_acc": train_acc,
                         "test_acc": test_acc}
        print()
        print(f"    --- {name} " + "-" * max(0, 60 - len(name)))
        kv("train accuracy", f"{train_acc:.4f}")
        kv("test accuracy", f"{test_acc:.4f}")
        kv("5-fold CV accuracy (mean +/- std)",
           f"{cv_scores['test_accuracy'].mean():.4f} +/- "
           f"{cv_scores['test_accuracy'].std():.4f}")
        kv("5-fold CV ransomware recall",
           f"{cv_scores['test_recall'].mean():.4f} +/- "
           f"{cv_scores['test_recall'].std():.4f}")
        kv("5-fold CV ransomware F1",
           f"{cv_scores['test_f1'].mean():.4f} +/- "
           f"{cv_scores['test_f1'].std():.4f}")
        overfit = train_acc - test_acc
        kv("train-test gap (overfit indicator)", f"{overfit:+.4f}")

    # ------------------------------------------------------------------ 3
    section("3. Baseline vs trained models (test accuracy)")
    rows = []
    for name, r in results.items():
        rows.append([name, f"{r['train_acc']:.4f}", f"{r['test_acc']:.4f}",
                     f"{r['cv']['test_accuracy'].mean():.4f}",
                     f"{r['cv']['test_f1'].mean():.4f}"])
    print_metric_table(rows, ["model", "train acc", "test acc", "CV acc", "CV F1 (ransomware)"])

    baseline_acc = results["majority_baseline"]["test_acc"]
    print()
    for name in ("random_forest", "logistic_regression"):
        gain = results[name]["test_acc"] - baseline_acc
        kv(f"{name} gain over majority baseline", f"{gain:+.4f} accuracy")
    note("""
        The majority baseline has zero recall for ransomware by
        construction, so any positive ransomware F1 from the trained
        models is a real improvement -- even at equal accuracy.
    """)

    # ------------------------------------------------------------------ 4
    section("4. Feature importance (Random Forest, top 8)")
    rf = results["random_forest"]["pipeline"]
    importances = pd.Series(
        rf.named_steps["model"].feature_importances_, index=FEATURES
    ).sort_values(ascending=False)
    rows = [[f"{i + 1}", f, f"{v:.4f}", f"{100 * v / importances.sum():.1f}%"]
            for i, (f, v) in enumerate(importances.head(8).items())]
    print_metric_table(rows, ["rank", "feature", "importance", "share"])

    fig, ax = plt.subplots(figsize=(7, 4))
    importances.head(8)[::-1].plot.barh(ax=ax, color="#c0392b")
    ax.set_title("Random Forest -- top 8 feature importances")
    ax.set_xlabel("importance")
    ax.grid(axis="x", alpha=0.3)
    save_fig(fig, "feature_importance.png")

    # ------------------------------------------------------------------ 5
    section("5. Save trained models")
    MODEL_DIR = MODEL_RF.parent
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, r in results.items():
        path = {"random_forest": MODEL_RF,
                "logistic_regression": MODEL_LR,
                "majority_baseline": MODEL_BASELINE}[name]
        joblib.dump(r["pipeline"], path)
        kv(f"{name} ->", path)

    print()
    print("    Models trained and saved. Next: Step 5 evaluates them on the test set.")
    print("    >>> Run this code block and take a screenshot of the console")
    print("        output for your report.")


if __name__ == "__main__":
    main()
