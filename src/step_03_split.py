"""
step_03_split.py -- STEP 3: Reproducible train/test split WITHOUT leakage.

What "no leakage" means here, and how each part of this script enforces it:

  L1  Split FIRST, preprocess SECOND.  The train/test split happens before
      anything is fitted, so statistics computed later (medians, means,
      standard scalers) come from the training set only.
  L2  Metadata is dropped.            sample_id / family / label never
      reach the model -- 'family' would leak the answer.
  L3  Stratified split.               Both splits keep the same
      ransomware:benign ratio, so metrics stay comparable.
  L4  Seeded and verifiable.          config.SEED + sha256 of the source
      CSV are recorded in split_metadata.json; duplicate feature vectors
      are checked across the two splits.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    DATASET_CSV,
    FEATURES,
    ID_COLUMNS,
    SEED,
    TARGET,
    TEST_SIZE,
    TRAIN_CSV,
    TEST_CSV,
    SPLIT_META,
    ensure_dirs,
)
from utils import banner, kv, note, print_metric_table, require_python_310, section


def sha256_of(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main() -> None:
    require_python_310()
    ensure_dirs()

    banner("STEP 3 - REPRODUCIBLE TRAIN/TEST SPLIT (NO DATA LEAKAGE)")

    if not DATASET_CSV.exists():
        raise SystemExit(
            f"[ERROR] {DATASET_CSV} not found.\n"
            "        Run Step 1 first:  python3 src/step_01_dataset.py")

    df = pd.read_csv(DATASET_CSV)
    kv("Source dataset", DATASET_CSV)
    kv("Source sha256", sha256_of(DATASET_CSV)[:32] + "...")
    kv("Rows before split", len(df))

    # ---------------------------------------------------------------- L2
    section("1. Drop metadata columns before any fitting")
    # evasion_flag is report-only bookkeeping from Step 1: it must never
    # reach the model either (it would tell the model who was distorted).
    metadata_cols = ID_COLUMNS + ["evasion_flag"]
    dropped = [c for c in metadata_cols if c in df.columns]
    X = df.drop(columns=dropped)
    y = df[TARGET]
    kv("Dropped (kept out of the model)", ", ".join(dropped))
    kv("Remaining feature columns", len(X.columns))
    assert list(X.columns) == FEATURES, "Feature order must match config.FEATURES"
    print("    [OK] Column order matches config.FEATURES exactly.")

    # ---------------------------------------------------------------- L1/L3
    section("2. Stratified, seeded split (split BEFORE preprocessing)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,               # preserves the class ratio in both splits
        shuffle=True,
    )
    train_df = df.loc[X_train.index].reset_index(drop=True)
    test_df = df.loc[X_test.index].reset_index(drop=True)
    kv("test_size", f"{TEST_SIZE:.0%}")
    kv("random_state", SEED)
    kv("Training rows", len(train_df))
    kv("Test rows", len(test_df))

    rows = []
    for name, frame in (("train", train_df), ("test", test_df), ("full", df)):
        n0 = int((frame[TARGET] == 0).sum())
        n1 = int((frame[TARGET] == 1).sum())
        rows.append([name, str(n0), str(n1), str(len(frame)),
                     f"{100 * n1 / len(frame):.1f}%"])
    print()
    print_metric_table(rows, ["split", "benign", "ransomware", "total", "ransomware share"])

    # ---------------------------------------------------------------- L4
    section("3. Leakage checks (all must pass)")
    train_ids, test_ids = set(train_df["sample_id"]), set(test_df["sample_id"])
    train_vecs = set(map(tuple, train_df[FEATURES].to_numpy()))
    test_vecs = set(map(tuple, test_df[FEATURES].to_numpy()))

    checks = [
        ("no sample_id appears in both splits", not (train_ids & test_ids)),
        ("every sample_id landed in exactly one split",
         len(train_ids | test_ids) == len(df)),
        ("no duplicated feature vector crosses the split",
         not (train_vecs & test_vecs)),
        ("no duplicated rows inside train", not train_df.duplicated().sum()),
        ("no duplicated rows inside test", not test_df.duplicated().sum()),
        ("target column is not among the features", TARGET not in X.columns),
        ("metadata columns are not among the features",
         not (set(dropped) & set(X.columns))),
        ("class balance preserved (|share diff| < 1 pp)",
         abs(train_df[TARGET].mean() - df[TARGET].mean()) < 0.01
         and abs(test_df[TARGET].mean() - df[TARGET].mean()) < 0.01),
    ]
    all_ok = True
    for text, passed in checks:
        all_ok &= bool(passed)
        print(f"    [{'PASS' if passed else 'FAIL'}] {text}")

    note("""
        Imputation (median) and scaling (StandardScaler) are NOT applied
        here on purpose: they are steps inside each model's Pipeline in
        Step 4, fitted on the training split only. Doing them before the
        split would let test statistics leak into training.
    """)

    # ---------------------------------------------------------------- save
    section("4. Persist splits for the next steps")
    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dataset": str(DATASET_CSV),
        "source_sha256": sha256_of(DATASET_CSV),
        "seed": SEED,
        "test_size": TEST_SIZE,
        "split_strategy": "sklearn.model_selection.train_test_split(stratify=label)",
        "rows_total": int(len(df)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "class_balance": {
            "train": {str(k): int(v) for k, v in train_df[TARGET].value_counts().sort_index().items()},
            "test": {str(k): int(v) for k, v in test_df[TARGET].value_counts().sort_index().items()},
        },
        "features": FEATURES,
        "dropped_columns": dropped,
        "leakage_checks_passed": all_ok,
    }
    SPLIT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    kv("Training CSV", TRAIN_CSV)
    kv("Test CSV", TEST_CSV)
    kv("Split metadata", SPLIT_META)

    print()
    print(f"    Leakage checks: {'ALL PASSED' if all_ok else 'FAILED -- do not proceed'}")
    print("    >>> Run this code block and take a screenshot of the console")
    print("        output for your report.")


if __name__ == "__main__":
    main()
