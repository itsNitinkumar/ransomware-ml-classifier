# Project 9 — Machine Learning Malware Classifier (Ransomware Focus)

Train and evaluate a baseline classifier on labelled, pre-extracted **static file
features** to detect ransomware, then analyse **one specific ransomware sample**.

Everything is safe: no malware is downloaded or executed — every column is a
static feature (PE header, imports, section entropy, string indicators).

| Rubric item | Where it is covered |
|---|---|
| Load a documented labelled dataset | Step 1 (+ data dictionary) |
| Inspect labels, missing values, class balance | Step 2 |
| Reproducible train/test split, **no leakage** | Step 3 (8 automated leakage checks) |
| Baseline model (Random Forest / LogReg) | Step 4 |
| Compare against majority-class baseline | Steps 4 and 5 (DummyClassifier) |
| Confusion matrix, precision, recall, F1, class balance | Step 5 |
| Single ransomware sample analysis | Step 6 |
| Dataset limitations, false positives, generalisation | Step 7 |
| Screenshot of every process | Each step ends with the screenshot reminder |

---

## Setup (run once)

```bash
cd /home/nitin/Documents/aditya
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import sklearn, pandas, matplotlib; print('ready')"
```

> Every command below assumes the virtual environment is activated
> (`source .venv/bin/activate`). Replace `python` with `.venv/bin/python`
> if you prefer not to activate it.

**Report helper (optional):** `| tee reports/console/step_0X.txt` saves a text
copy of each console output alongside your screenshots.

---

## Step 1 — Data Loading / Dataset Generation

```bash
python src/step_01_dataset.py | tee reports/console/step_01.txt
```

Generates `data/ransomware_pe_features.csv`: 1,200 rows (700 benign / 500
ransomware) × 20 documented static features, plus a data dictionary
(`data/data_dictionary.csv`). The generator is seeded (`SEED = 42`) and
deliberately injects realistic messiness — swapped-profile hard cases and 23
missing cells — so later steps produce genuine false positives/negatives.

**Screenshot the whole console output**, especially the first-10-rows preview,
the class-balance table, the data dictionary and the PASS sanity checks.

> Run this code block and take a screenshot of the console output for your report.

---

## Step 2 — Data Inspection (labels, missing values, class balance)

```bash
python src/step_02_inspection.py | tee reports/console/step_02.txt
```

Six sections: label distribution and imbalance ratio → missing values per
column → duplicates and data types → metadata/leakage risk (`family` vs `label`
cross-tab) → descriptive statistics for all 20 features → class-conditional
means showing which features separate the classes.

**Screenshot sections 1, 2 and 4** (labels, missing values, leakage cross-tab);
sections 5–6 are useful for the appendix.

> Run this code block and take a screenshot of the console output for your report.

---

## Step 3 — Data Splitting (reproducible, no leakage)

```bash
python src/step_03_split.py | tee reports/console/step_03.txt
```

Drops metadata (`sample_id`, `family`, `label`, `evasion_flag`), then performs a
**stratified 75/25 split with `random_state=42`** and runs 8 automated leakage
checks (no ID overlap, no duplicated feature vector crossing the split, class
balance preserved, …). Writes `data/train.csv`, `data/test.csv` and
`data/split_metadata.json` (includes the sha256 of the source dataset).

**Screenshot the split table and the block of `[PASS]` leakage checks** — this
is your evidence that no leakage was introduced.

> Run this code block and take a screenshot of the console output for your report.

---

## Step 4 — Model Training

```bash
python src/step_04_train.py | tee reports/console/step_04.txt
```

Trains three pipelines on the same training split: **Random Forest**,
**Logistic Regression** and a **majority-class baseline**
(`DummyClassifier(strategy="most_frequent")`). Preprocessing (median imputation,
standardisation) lives *inside* each pipeline, so it is fitted on training data
only. Reports train/test accuracy, 5-fold stratified CV (accuracy, ransomware
recall, F1), the train–test overfit gap, the conceptual baseline comparison, and
Random Forest feature importances.

**Screenshot sections 1 (baseline explanation), 2 (training/CV), 3 (comparison
table) and 4 (feature importances)** — plus the `feature_importance.png` figure.

> Run this code block and take a screenshot of the console output for your report.

---

## Step 5 — Evaluation Metrics

```bash
python src/step_05_evaluate.py | tee reports/console/step_05.txt
```

Outputs, on the held-out test set: the confusion matrix (raw TN/FP/FN/TP counts
and plain-English meanings), an **error autopsy** attributing every FP/FN to the
deliberately swapped-profile rows, precision/recall/F1 per model, the full
classification report, a **threshold sweep** (thresholds chosen on
cross-validated *training* predictions — never on the test set), ROC and
Precision-Recall curves, and a model-comparison bar chart. Saves
`reports/metrics.json`.

**Screenshot sections 1–4 and the threshold trade-off table** (the
"max achievable recall" row shows 0.984 recall at the cost of 97 false
positives). Save the three figures:
`confusion_matrix_rf.png`, `roc_pr_curves.png`, `model_comparison.png`.

> Run this code block and take a screenshot of the console output for your report.
> Also save the PNG figures for the report.

---

## Step 6 — Single Sample Analysis

```bash
python src/step_06_single_sample.py | tee reports/console/step_06.txt
```

Feeds the pre-extracted feature vector of **one ransomware sample**
(`config.SINGLE_SAMPLE`, an illustrative LockBit-style vector) through the
trained models: prints the full 20-feature vector with descriptions, verifies
column order against training, reports `P(ransomware)` from Random Forest,
Logistic Regression and the majority baseline, the verdict against the operating
threshold, the top driving features versus benign/ransomware training means, and
a plain-English interpretation with caveats. Saves
`reports/single_sample_result.json`.

To analyse **your own sample**, replace the numbers in
`SINGLE_SAMPLE["features"]` inside `src/config.py` with the values your
extractor produces, then re-run this step.

**Screenshot the whole output** (the prediction banner in section 3 is the key
image for the report).

> Run this code block and take a screenshot of the console output for your report.

---

## Step 7 — Limitations and Generalisation

```bash
python src/step_07_limitations.py | tee reports/console/step_07.txt
```

Prints the measured numbers first (FP, FN, recall, precision, ROC AUC pulled
from `reports/metrics.json`), then a structured discussion: dataset limitations,
false-positive causes and mitigations, false-negative causes, generalisation and
evaluation caveats (single split, drift, threshold selection, no calibration),
safety/scope, and recommended next steps. Writes the same content as Markdown to
`reports/limitations.md`.

**Screenshot the measured-numbers block and sections 1–4.**

> Run this code block and take a screenshot of the console output for your report.

---

## Step 8 — Live Demo: proof the model is working

```bash
python src/step_08_live_demo.py | tee reports/console/step_08.txt
```

One command, one screenshot, everything recomputed **live from the saved
`models/random_forest.joblib`** (nothing is read from a cached metrics file):

1. the artefact exists, loads, and contains 300 fitted trees;
2. fresh metrics on the 300 unseen test files (0.9600 accuracy, 0.9280 recall)
   versus the majority baseline;
3. class separation — mean P(ransomware) 0.088 on benign vs 0.843 on
   ransomware (gap 0.755), with the 3 FP / 9 FN visible as the extremes;
4. the single ransomware sample is flagged (P = 0.8933);
5. **bidirectional sensitivity** — rewriting the sample's features to look
   benign drops P to 0.0600 (verdict flips to *benign*), and weaponising a
   benign file raises P to 0.6800 (verdict flips to *ransomware*), proving the
   model reads its inputs instead of returning a constant.

Ends with a `VERDICT: 9/9 CHECKS PASSED -> MODEL IS WORKING` summary block.

**Screenshot the entire output — especially the final verdict block.**

> Run this code block and take a screenshot of the console output for your report.

---

## Step 9 — Demo website (shareable with anyone)

```bash
python src/build_website.py                 # -> website/index.html (3.8 MiB)
```

Two ways to demo it:

```bash
# A. Zero-install: email/WhatsApp website/index.html — double-click it.
#    Works fully offline; the 300-tree model is embedded in the file.

# B. With the Python backend (real scikit-learn serving the predictions):
cd website && ../.venv/bin/python app.py     # -> http://127.0.0.1:5000
# add --host 0.0.0.0 to make it reachable over your LAN at the demo
```

What's on the site: rubric coverage table, dataset & class balance, pipeline /
leakage checks, full evaluation (confusion matrix, P/R/F1, threshold trade-off,
error autopsy, ROC AUC, all 4 figures), an **interactive classifier** (edit the
20 features → instant verdict from the real model), the single-sample analysis,
limitations, and screenshots of all 8 steps.

Trust mechanism: the page embeds 40 labelled samples with their Python
probabilities and re-computes them in the browser on load — the badge reads
**"model parity: 40/40 samples match Python exactly"**. The browser model is
bit-identical to scikit-learn (same float32 traversal), so offline demos give
the same numbers as the Flask backend.

---

## Run everything in one go

```bash
for s in 01_dataset 02_inspection 03_split 04_train 05_evaluate 06_single_sample 07_limitations 08_live_demo; do
  n=${s%%_*}
  python "src/step_${s}.py" > "reports/console/step_${n}.txt" 2>&1 || break
done
python src/make_screenshots.py
python src/build_report_html.py          # -> reports/REPORT.html + REPORT.pdf
python src/build_website.py              # -> website/index.html
ls -R reports website
```

---

## Files produced

```
data/ransomware_pe_features.csv   full labelled dataset
data/data_dictionary.csv          documented feature list
data/train.csv, data/test.csv     leakage-free splits (900 / 300 rows)
data/split_metadata.json          seed, sizes, sha256, leakage-check result
models/*.joblib                   trained RF / LogReg / majority baseline
reports/metrics.json              all evaluation metrics
reports/single_sample_result.json Step 6 verdict
reports/limitations.md            Step 7 write-up (paste into the report)
reports/REPORT.md, REPORT.html, REPORT.pdf   the full report (figures +
                                  console screenshots embedded)
website/index.html                self-contained demo site (model embedded)
website/app.py                    Flask backend (real scikit-learn inference)
reports/figures/*.png             feature_importance, confusion_matrix_rf,
                                  roc_pr_curves, model_comparison
reports/screenshots/step_0X.png   terminal screenshots of every step
reports/console/step_0X.txt       captured console outputs
```

## Headline results (seed 42)

| Model | Accuracy | Precision | Recall | F1 (ransomware) |
|---|---|---|---|---|
| Random Forest | 0.9600 | 0.9748 | 0.9280 | 0.9508 |
| Logistic Regression | 0.9600 | 0.9748 | 0.9280 | 0.9508 |
| Majority baseline | 0.5833 | 0.0000 | 0.0000 | 0.0000 |

Confusion matrix (Random Forest): **TN 172, FP 3, FN 9, TP 116** — all 12 errors
came from the swapped-profile hard cases created in Step 1.
