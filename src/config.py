"""
config.py -- Shared configuration for the Ransomware ML Classifier project.

Everything that must stay identical across all seven steps lives here:
paths, the random seed, the ordered feature list, and plotting defaults.

Keeping the feature list in ONE place is what guarantees that the training
pipeline and the "single sample" prediction use the same column order.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
CONSOLE_DIR = REPORT_DIR / "console"

DATASET_CSV = DATA_DIR / "ransomware_pe_features.csv"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
SPLIT_META = DATA_DIR / "split_metadata.json"

MODEL_RF = MODEL_DIR / "random_forest.joblib"
MODEL_LR = MODEL_DIR / "logistic_regression.joblib"
MODEL_BASELINE = MODEL_DIR / "majority_baseline.joblib"

METRICS_JSON = REPORT_DIR / "metrics.json"
SINGLE_SAMPLE_JSON = REPORT_DIR / "single_sample_result.json"

# ---------------------------------------------------------------------------
# 2. Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.25
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# 3. Schema
# ---------------------------------------------------------------------------
TARGET = "label"                 # 1 = ransomware, 0 = benign
POSITIVE_NAME = "ransomware"
NEGATIVE_NAME = "benign"

# Columns that are metadata only. If any of these reach the model you have
# label leakage (``family`` basically *is* the answer), so they are dropped.
ID_COLUMNS = ["sample_id", "family", "label"]

# Pre-extracted static PE / file features. All numeric, all safe to compute
# on a file that is never executed.
FEATURES = [
    "file_size_kb",
    "entropy_overall",
    "num_sections",
    "max_section_entropy",
    "mean_section_entropy",
    "num_imports",
    "num_dlls",
    "num_crypto_api_calls",
    "num_process_api_calls",
    "num_file_api_calls",
    "num_registry_api_calls",
    "num_network_api_calls",
    "num_suspicious_strings",
    "num_urls",
    "num_exported_functions",
    "is_signed",
    "has_debug_symbols",
    "packed_score",
    "write_exec_section_ratio",
    "timestamp_anomaly",
]

# Human-readable descriptions, used in the report and the single-sample
# explanation so a reader who is not a reverse engineer can follow along.
FEATURE_DESCRIPTIONS = {
    "file_size_kb": "Size of the file in KiB",
    "entropy_overall": "Shannon entropy of the whole file (bits/byte, 0-8)",
    "num_sections": "Number of PE sections",
    "max_section_entropy": "Entropy of the most random section (packing/encryption signal)",
    "mean_section_entropy": "Average entropy across all sections",
    "num_imports": "Number of imported API functions",
    "num_dlls": "Number of imported DLLs",
    "num_crypto_api_calls": "Imports from crypto APIs (CryptEncrypt, BCryptEncrypt, ...)",
    "num_process_api_calls": "Imports from process/exec APIs (CreateProcess, WinExec, ...)",
    "num_file_api_calls": "Imports from file APIs (CreateFileW, WriteFile, ...)",
    "num_registry_api_calls": "Imports from registry APIs (RegSetValueExW, ...)",
    "num_network_api_calls": "Imports from network APIs (WinINet, WSAStartup, ...)",
    "num_suspicious_strings": "Matches for ransom/anti-recovery strings (vssadmin, bcdedit, ...)",
    "num_urls": "Number of embedded URLs",
    "num_exported_functions": "Number of exported functions",
    "is_signed": "1 if the binary carries a valid Authenticode signature",
    "has_debug_symbols": "1 if a debug directory / symbols are present",
    "packed_score": "Heuristic packer score in [0, 1]",
    "write_exec_section_ratio": "Fraction of sections that are both writable and executable",
    "timestamp_anomaly": "1 if the PE timestamp is implausible (future/zero/epoch)",
}

# The single ransomware sample analysed in Step 6.
# Values are deliberately expressed exactly as they would come out of a
# static feature extractor (e.g. pefile + capa + strings) on a real binary.
# This vector is an ILLUSTRATIVE LockBit-style sample, not a live hash.
SINGLE_SAMPLE = {
    "sample_name": "sample_ransomware_01 (LockBit-style, illustrative)",
    "family_guess": "LockBit 3.0 / Black",
    "features": {
        "file_size_kb": 268.4,
        "entropy_overall": 7.61,
        "num_sections": 5,
        "max_section_entropy": 7.94,
        "mean_section_entropy": 7.12,
        "num_imports": 43,
        "num_dlls": 4,
        "num_crypto_api_calls": 9,
        "num_process_api_calls": 6,
        "num_file_api_calls": 24,
        "num_registry_api_calls": 11,
        "num_network_api_calls": 2,
        "num_suspicious_strings": 7,
        "num_urls": 1,
        "num_exported_functions": 0,
        "is_signed": 0,
        "has_debug_symbols": 0,
        "packed_score": 0.87,
        "write_exec_section_ratio": 0.60,
        "timestamp_anomaly": 1,
    },
}

# Operating threshold. For ransomware detection a false negative (missed
# ransomware) is far more expensive than a false positive, so we use a
# recall-oriented threshold chosen in Step 5 rather than the naive 0.50.
DEFAULT_THRESHOLD = 0.50


def ensure_dirs() -> None:
    """Create every output directory the scripts write into."""
    for directory in (DATA_DIR, MODEL_DIR, REPORT_DIR,
                      FIGURE_DIR, CONSOLE_DIR):
        directory.mkdir(parents=True, exist_ok=True)
