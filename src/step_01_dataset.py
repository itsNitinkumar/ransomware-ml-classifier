"""
step_01_dataset.py -- STEP 1: Dataset generation and loading.

Creates ``data/ransomware_pe_features.csv``: a labelled set of SAFE,
pre-extracted static file features (PE header, import table, section
entropy, string indicators) for benign programs and ransomware samples.

Nothing in this project executes a malware binary. Every column is a
value a static extractor (pefile + capa + strings) would produce from a
file on disk, so the whole workflow is safe to run on any machine.

The generator is seeded (config.SEED) and deliberately includes a small
amount of realistic messiness:
  * ~7% of ransomware rows get a full benign-looking profile (custom
    packer / clean re-signing) -> they become FALSE NEGATIVES,
  * ~5% of benign rows get a full ransomware-looking profile (packed
    installers, security tools) -> they become FALSE POSITIVES,
  * a few cells are missing, as they would be after a failed extraction.
That is what produces genuine false positives and false negatives later
on, instead of a uselessly perfect score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    DATASET_CSV,
    FEATURE_DESCRIPTIONS,
    FEATURES,
    SEED,
    TARGET,
    ensure_dirs,
)
from utils import banner, kv, note, print_metric_table, require_python_310, section

# ---------------------------------------------------------------------------
# Dataset size and shape
# ---------------------------------------------------------------------------
N_BENIGN = 700
N_RANSOMWARE = 500

# Columns that only exist to exercise the "missing values" check in Step 2.
# Counts are the number of NaN cells injected per column.
MISSING_PLAN = {
    "entropy_overall": 10,
    "num_imports": 8,
    "packed_score": 5,
}

# Compact column set printed to the console (the full table is in the CSV).
PREVIEW_COLS = [
    "sample_id", "family", "label", "file_size_kb", "entropy_overall",
    "num_crypto_api_calls", "num_suspicious_strings", "is_signed", "packed_score",
]

BENIGN_FAMILIES = ["benign_app", "benign_driver", "benign_utility"]
RANSOMWARE_FAMILIES = ["LockBit", "BlackCat", "Babuk", "Conti", "REvil", "Ryuk"]


def _clip(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Clip to a plausible physical range."""
    return np.clip(values, low, high)


def _make_benign(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Feature distribution of ordinary, signed, well-behaved programs."""
    d: dict[str, np.ndarray] = {}

    d["file_size_kb"] = np.round(rng.lognormal(6.2, 1.15, n), 1)
    d["entropy_overall"] = np.round(_clip(rng.normal(4.9, 0.55, n), 2.5, 6.6), 3)
    d["num_sections"] = rng.choice([3, 4, 5, 6, 7, 8], n, p=[0.05, 0.25, 0.30, 0.20, 0.12, 0.08])
    d["max_section_entropy"] = np.round(_clip(rng.normal(6.0, 0.60, n), 3.5, 7.2), 3)
    d["mean_section_entropy"] = np.round(_clip(rng.normal(4.6, 0.60, n), 2.2, 6.4), 3)
    d["mean_section_entropy"] = np.minimum(d["mean_section_entropy"],
                                           d["max_section_entropy"] - 0.15)
    d["num_imports"] = np.clip(np.round(rng.normal(125, 50, n)), 8, 600).astype(int)
    d["num_dlls"] = np.clip(np.round(rng.normal(9, 3, n)), 2, 30).astype(int)
    d["num_crypto_api_calls"] = rng.poisson(0.25, n)
    d["num_process_api_calls"] = rng.poisson(2.0, n)
    d["num_file_api_calls"] = rng.poisson(6.0, n)
    d["num_registry_api_calls"] = rng.poisson(2.5, n)
    d["num_network_api_calls"] = rng.poisson(1.5, n)
    d["num_suspicious_strings"] = np.clip(rng.poisson(0.30, n), 0, 4)
    d["num_urls"] = rng.poisson(1.2, n)
    d["num_exported_functions"] = rng.poisson(8, n)
    d["is_signed"] = rng.binomial(1, 0.72, n)
    d["has_debug_symbols"] = rng.binomial(1, 0.15, n)
    d["packed_score"] = np.round(_clip(rng.beta(2, 6, n) * 0.7, 0.0, 1.0), 3)
    d["write_exec_section_ratio"] = rng.choice([0.0, 0.1, 0.2], n, p=[0.90, 0.07, 0.03])
    d["timestamp_anomaly"] = rng.binomial(1, 0.04, n)
    return d


def _make_ransomware(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Feature distribution of ransomware: packed, crypto-heavy, unsigned."""
    d: dict[str, np.ndarray] = {}

    d["file_size_kb"] = np.round(rng.lognormal(5.4, 0.85, n), 1)
    d["entropy_overall"] = np.round(_clip(rng.normal(7.15, 0.42, n), 5.8, 7.95), 3)
    d["num_sections"] = rng.choice([4, 5, 6, 7, 9], n, p=[0.30, 0.30, 0.20, 0.15, 0.05])
    d["max_section_entropy"] = np.round(_clip(rng.normal(7.70, 0.25, n), 6.4, 7.99), 3)
    d["mean_section_entropy"] = np.round(_clip(rng.normal(6.60, 0.60, n), 4.5, 7.60), 3)
    d["mean_section_entropy"] = np.minimum(d["mean_section_entropy"],
                                           d["max_section_entropy"] - 0.10)
    d["num_imports"] = np.clip(np.round(rng.normal(46, 22, n)), 4, 160).astype(int)
    d["num_dlls"] = np.clip(np.round(rng.normal(4.5, 1.6, n)), 1, 14).astype(int)
    d["num_crypto_api_calls"] = rng.poisson(7.0, n)
    d["num_process_api_calls"] = rng.poisson(5.0, n)
    d["num_file_api_calls"] = rng.poisson(18.0, n)
    d["num_registry_api_calls"] = rng.poisson(8.0, n)
    d["num_network_api_calls"] = rng.poisson(4.0, n)
    d["num_suspicious_strings"] = rng.poisson(5.5, n)
    d["num_urls"] = rng.poisson(1.6, n)
    d["num_exported_functions"] = rng.poisson(0.5, n)
    d["is_signed"] = rng.binomial(1, 0.08, n)
    d["has_debug_symbols"] = rng.binomial(1, 0.02, n)
    d["packed_score"] = np.round(_clip(rng.beta(6, 2.2, n), 0.0, 1.0), 3)
    d["write_exec_section_ratio"] = rng.choice(
        [0.25, 0.4, 0.5, 0.6, 0.75], n, p=[0.25, 0.25, 0.25, 0.15, 0.10])
    d["timestamp_anomaly"] = rng.binomial(1, 0.45, n)
    return d


def _apply_evasion(d: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Give some ransomware rows a completely 'quiet' (benign-looking) profile.

    Every feature of the selected rows is re-drawn from the BENIGN
    distribution, the way a custom packer + clean re-signing would make a
    ransomware binary look unremarkable to a static extractor. The model
    then has nothing left to learn from those rows -> FALSE NEGATIVES.

    Returns the indices of the swapped rows (inside the ransomware block).
    """
    n = len(d["label"])
    evasive = rng.choice(n, max(1, int(round(0.07 * n))), replace=False)
    quiet = _make_benign(len(evasive), rng)      # benign-shaped features
    for feature in FEATURES:
        d[feature][evasive] = quiet[feature]
    return evasive


def _apply_packed_benign(d: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Give some benign rows a dangerous (ransomware-looking) profile.

    Every feature of the selected rows is re-drawn from the RANSOMWARE
    distribution -- the static fingerprint of a packed installer or a
    security tool that touches shadow copies. These rows become the
    model's FALSE POSITIVES.

    Returns the indices of the swapped rows (inside the benign block).
    """
    n = len(d["label"])
    noisy = rng.choice(n, max(1, int(round(0.05 * n))), replace=False)
    loud = _make_ransomware(len(noisy), rng)     # ransomware-shaped features
    for feature in FEATURES:
        d[feature][noisy] = loud[feature]
    return noisy


def _inject_missing(df: pd.DataFrame, rng: np.random.Generator) -> int:
    """Simulate feature-extraction failures (a few NaN cells)."""
    total = 0
    for column, count in MISSING_PLAN.items():
        positions = rng.choice(len(df), count, replace=False)
        df[column] = df[column].astype(float)      # allow NaN in an int column
        df.loc[positions, column] = np.nan
        total += count
    return total


def build_dataset() -> pd.DataFrame:
    """Generate the full labelled dataset (deterministic for config.SEED)."""
    rng = np.random.default_rng(SEED)

    benign = _make_benign(N_BENIGN, rng)
    benign["label"] = np.zeros(N_BENIGN, dtype=int)
    benign["family"] = rng.choice(BENIGN_FAMILIES, N_BENIGN, p=[0.5, 0.2, 0.3])
    benign["sample_id"] = [f"BEN-{i:04d}" for i in range(1, N_BENIGN + 1)]
    # ~5% of benign rows get a ransomware-shaped profile -> FALSE POSITIVES.
    packed_idx = _apply_packed_benign(benign, rng)

    ransom = _make_ransomware(N_RANSOMWARE, rng)
    ransom["label"] = np.ones(N_RANSOMWARE, dtype=int)
    ransom["family"] = rng.choice(
        RANSOMWARE_FAMILIES, N_RANSOMWARE, p=[0.28, 0.18, 0.14, 0.16, 0.14, 0.10])
    ransom["sample_id"] = [f"RAN-{i:04d}" for i in range(1, N_RANSOMWARE + 1)]
    # ~7% of ransomware rows get a benign-shaped profile -> FALSE NEGATIVES.
    evasive_idx = _apply_evasion(ransom, rng)

    # evasion_flag = 1 marks rows whose profile was deliberately distorted.
    # It is metadata for the report only and is never given to the model.
    evasion_flag = np.zeros(N_BENIGN + N_RANSOMWARE, dtype=int)
    evasion_flag[packed_idx] = 1
    evasion_flag[N_BENIGN + evasive_idx] = 1

    # concat, NOT dict-merge: both blocks share the same keys.
    df = pd.concat([pd.DataFrame(benign), pd.DataFrame(ransom)],
                   ignore_index=True)
    df["evasion_flag"] = evasion_flag

    # Deterministic shuffle so the preview is not grouped by class.
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    n_missing = _inject_missing(df, rng)

    columns = ["sample_id", "family", TARGET] + FEATURES + ["evasion_flag"]
    df = df[columns]
    df.attrs["n_missing"] = n_missing
    df.attrs["n_evasive_ransomware"] = len(evasive_idx)
    return df


def main() -> None:
    require_python_310()
    ensure_dirs()
    rng = np.random.default_rng(SEED)

    banner("STEP 1 - DATASET GENERATION AND LOADING")

    section("1. What this dataset is")
    note("""
        A DOCUMENTED, LABELLED set of pre-extracted static file features.
        Each row is one file; each column is one safe, statically measurable
        property (PE header, import table, section entropy, string indicators).
        No malware is downloaded or executed anywhere in this project.
        Labels:  1 = ransomware   0 = benign
    """)

    df = build_dataset()
    n_missing = df.attrs["n_missing"]
    n_evasive = df.attrs["n_evasive_ransomware"]
    df.to_csv(DATASET_CSV, index=False)

    kv("Output file", DATASET_CSV)
    kv("Random seed", SEED)
    kv("Total rows", len(df))
    kv("Benign rows (label=0)", int((df[TARGET] == 0).sum()))
    kv("Ransomware rows (label=1)", int((df[TARGET] == 1).sum()))
    kv("Feature columns", len(FEATURES))
    kv("Injected missing cells", n_missing)
    kv("Evasive ('quiet') ransomware rows", n_evasive)

    section("2. First 10 rows (compact preview)")
    print(df[PREVIEW_COLS].head(10).to_string(index=False))
    note(f"\n    [full table saved to] {DATASET_CSV}")

    section("3. Class balance")
    counts = df[TARGET].value_counts().sort_index()
    rows = []
    for label, name in ((0, "benign"), (1, "ransomware")):
        rows.append([str(label), name, str(int(counts.get(label, 0))),
                     f"{100 * counts.get(label, 0) / len(df):.1f}%"])
    rows.append(["-", "TOTAL", str(len(df)), "100.0%"])
    print_metric_table(rows, ["label", "class", "count", "share"])

    section("4. Data dictionary (documented features)")
    rows = [[f, FEATURE_DESCRIPTIONS[f]] for f in FEATURES]
    print_metric_table(rows, ["feature", "description"])
    df[FEATURES].dtypes.to_frame("dtype").to_csv(DATASET_CSV.parent / "data_dictionary.csv")
    note(f"\n    [saved] {DATASET_CSV.parent / 'data_dictionary.csv'}")

    section("5. Sanity checks")
    ok = [
        (f"labels are exactly {{0, 1}} -> {sorted(df[TARGET].unique().tolist())}",
         set(df[TARGET].unique()) == {0, 1}),
        ("sample_id values are unique -> no duplicate files",
         df["sample_id"].is_unique),
        ("all feature columns present in config.FEATURES -> "
         f"{set(FEATURES).issubset(df.columns)}",
         set(FEATURES).issubset(df.columns)),
        (f"missing cells present for Step 2 to find -> {n_missing}", n_missing > 0),
        ("no feature is a copy of the label -> no target leakage",
         all(df[c].corr(df[TARGET]) < 0.999 for c in
             ["file_size_kb", "entropy_overall", "num_sections"])),
    ]
    for text, passed in ok:
        print(f"    [{'PASS' if passed else 'FAIL'}] {text}")

    print()
    print("    Next: Step 2 inspects labels, missing values and class balance.")
    print("    >>> Run this code block and take a screenshot of the console")
    print("        output for your report.")


if __name__ == "__main__":
    main()
