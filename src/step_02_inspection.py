"""
step_02_inspection.py -- STEP 2: Data inspection.

Answers, with printed evidence, the three questions the rubric asks:
  1. What do the labels look like?        (distribution + class balance)
  2. Are there missing values?            (per column, total, percentage)
  3. Is the data clean enough to split?   (duplicates, dtypes, leakage risk)

Also prints descriptive statistics and class-conditional means so the
report can show *why* the features separate ransomware from benign files
before any model is trained.
"""

from __future__ import annotations

import pandas as pd

from config import DATASET_CSV, FEATURE_DESCRIPTIONS, FEATURES, TARGET, ID_COLUMNS
from utils import banner, kv, note, print_metric_table, require_python_310, section

# A few features that usually give the strongest visual separation.
KEY_FEATURES = [
    "entropy_overall", "num_crypto_api_calls", "num_suspicious_strings",
    "packed_score", "is_signed", "write_exec_section_ratio",
]


def main() -> None:
    require_python_310()

    banner("STEP 2 - DATA INSPECTION (LABELS, MISSING VALUES, CLASS BALANCE)")

    if not DATASET_CSV.exists():
        raise SystemExit(
            f"[ERROR] {DATASET_CSV} not found.\n"
            "        Run Step 1 first:  python3 src/step_01_dataset.py")

    df = pd.read_csv(DATASET_CSV)
    kv("Loaded file", DATASET_CSV)
    kv("Shape (rows x columns)", f"{df.shape[0]} x {df.shape[1]}")

    # ------------------------------------------------------------------ 1
    section("1. Labels")
    counts = df[TARGET].value_counts().sort_index()
    rows = [[str(k), "ransomware" if k == 1 else "benign", str(int(v)),
             f"{100 * v / len(df):.1f}%"] for k, v in counts.items()]
    print_metric_table(rows, ["label", "class", "count", "share"])
    majority = counts.max()
    minority = counts.min()
    kv("Majority class share", f"{100 * majority / len(df):.1f}%")
    kv("Minority class share", f"{100 * minority / len(df):.1f}%")
    kv("Imbalance ratio (maj:min)", f"{majority / minority:.2f} : 1")
    note("""
        Class balance matters: a model can score high accuracy by simply
        guessing the majority class. The imbalance here is mild, so accuracy
        alone is still meaningful -- but precision/recall/F1 (Step 5) remain
        the metrics of record for ransomware detection.
    """)

    # ------------------------------------------------------------------ 2
    section("2. Missing values")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("    [OK] No missing values anywhere in the dataset.")
    else:
        rows = [[col, FEATURE_DESCRIPTIONS.get(col, "-"), str(int(n)),
                 f"{100 * n / len(df):.3f}%"] for col, n in missing.items()]
        rows.append(["TOTAL", "-", str(int(missing.sum())),
                     f"{100 * missing.sum() / df.size:.4f}% of all cells"])
        print_metric_table(rows, ["column", "description", "missing", "share of column"])
        kv("Rows with >=1 missing value", int(df.isna().any(axis=1).sum()))
        kv("Target column missing values", int(df[TARGET].isna().sum()))
        note("""
            Missing cells come from realistic feature-extraction failures.
            They are NOT dropped row-wise here: dropping would shrink the
            dataset and could bias it. They are imputed with the TRAINING
            median inside the model pipeline in Step 3/4, which keeps the
            test set unseen during fitting (no leakage).
        """)

    # ------------------------------------------------------------------ 3
    section("3. Duplicates and data types")
    kv("Fully duplicated rows", int(df.duplicated().sum()))
    kv("Duplicated sample_id values", int(df["sample_id"].duplicated().sum()))
    kv("Duplicated feature vectors", int(df.duplicated(subset=FEATURES).sum()))
    kv("Target dtype", str(df[TARGET].dtype))
    non_numeric = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(df[c])]
    kv("Non-numeric feature columns", non_numeric if non_numeric else "none (all numeric)")
    kv("Memory usage", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KiB")

    # ------------------------------------------------------------------ 4
    section("4. Metadata / leakage risk")
    ct = pd.crosstab(df["family"], df[TARGET])
    print("    Cross-tabulation: family (metadata) vs label")
    print(ct.to_string())
    note("""
        'family' almost encodes the answer (benign_* families are all 0,
        malware families are all 1). Passing it to the model would be
        TARGET LEAKAGE. Step 3 therefore drops sample_id / family / label
        (and the report-only evasion_flag) before fitting; only the 20
        pre-extracted features reach the model.
    """)

    # ------------------------------------------------------------------ 5
    section("5. Descriptive statistics (all 20 features)")
    desc = df[FEATURES].describe().T
    rows = [[f, *[f"{v:.3g}" if isinstance(v, float) else str(v)
                 for v in (desc.loc[f, "count"], desc.loc[f, "mean"],
                           desc.loc[f, "std"], desc.loc[f, "min"],
                           desc.loc[f, "50%"], desc.loc[f, "max"])]]
            for f in FEATURES]
    print_metric_table(rows, ["feature", "count", "mean", "std", "min", "median", "max"])

    # ------------------------------------------------------------------ 6
    section("6. Class-conditional means (do the features separate?)")
    rows = []
    for f in KEY_FEATURES:
        b = df.loc[df[TARGET] == 0, f].mean()
        r = df.loc[df[TARGET] == 1, f].mean()
        std = df[f].std() or 1.0
        rows.append([f, f"{b:.3f}", f"{r:.3f}", f"{(r - b) / std:+.2f}",
                     FEATURE_DESCRIPTIONS[f][:52]])
    print_metric_table(
        rows, ["feature", "benign mean", "ransomware mean", "std diff", "what it measures"])
    note("""
        Large 'std diff' values (e.g. entropy, crypto imports, suspicious
        strings) are the signals a classifier can learn. Overlapping
        features are the honest reason some samples will be missed.
    """)

    print()
    print("    Inspection complete: dataset is clean enough to split.")
    print("    >>> Run this code block and take a screenshot of the console")
    print("        output for your report.")


if __name__ == "__main__":
    main()
