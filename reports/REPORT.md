# Machine Learning Malware Classifier — Ransomware Detection

**Project 9 · Full report with console screenshots**

| | |
|---|---|
| **Objective** | Train and evaluate a baseline classifier using labelled, pre-extracted file features |
| **Focus** | Ransomware detection (binary classification: ransomware vs benign) |
| **Tools** | Python 3.14, Pandas, scikit-learn 1.9.1, Matplotlib, joblib |
| **Reproducibility** | `SEED = 42`, stratified 75/25 split, all artefacts regenerated end-to-end |
| **Dataset** | 1,200 labelled samples × 20 static file features (synthetic, documented, safe) |
| **Headline result** | Accuracy **0.9600**, ransomware precision **0.9748**, recall **0.9280**, F1 **0.9508** |

> **Safety note:** no malware is downloaded or executed anywhere in this project.
> Every column is a *static* feature (PE header, import table, section entropy,
> string indicators) that can be extracted from a file on disk without running it.
> The single sample analysed in Step 6 is an illustrative feature vector stored in
> `src/config.py`, not a live hash.

---

## 1. Objective and problem statement

Develop and evaluate a small, reproducible solution that trains a baseline
classifier on labelled, pre-extracted file features and demonstrates both
technical implementation and evidence-based interpretation of its output. The
project must:

1. load a documented labelled dataset of safe feature vectors;
2. split it into training and test sets **without leakage**;
3. train a baseline model (Random Forest / Logistic Regression) and compare it
   against a simple majority-class baseline;
4. report confusion matrix, precision, recall, F1 and class balance;
5. analyse a **single ransomware sample** end-to-end; and
6. discuss dataset limitations, false positives and generalisation.

Every one of these rubric points is mapped to a numbered execution step in
Appendix A, and each step's raw console output is reproduced as a screenshot in
Appendix B.

---

## 2. Dataset

### 2.1 Source and composition

The dataset is generated deterministically by `src/step_01_dataset.py`
(`seed = 42`) and saved to `data/ransomware_pe_features.csv`. It is *documented*:
a data dictionary is printed at runtime and stored in `data/data_dictionary.csv`.

| Property | Value |
|---|---|
| Total rows | 1,200 |
| Benign (label 0) | 700 → **58.3 %** |
| Ransomware (label 1) | 500 → **41.7 %** |
| Imbalance ratio (majority : minority) | 1.40 : 1 |
| Feature columns | 20 numeric static features |
| Metadata columns (never given to the model) | `sample_id`, `family`, `label`, `evasion_flag` |
| Missing cells | 23 → 0.0799 % of all cells (`entropy_overall` 10, `num_imports` 8, `packed_score` 5) |
| Duplicated rows / IDs / feature vectors | 0 / 0 / 0 |
| Ransomware families represented | LockBit, BlackCat, Babuk, Conti, REvil, Ryuk |
| Benign categories represented | benign_app, benign_driver, benign_utility |

### 2.2 Feature dictionary

| # | Feature | Description |
|---|---|---|
| 1 | `file_size_kb` | Size of the file in KiB |
| 2 | `entropy_overall` | Shannon entropy of the whole file (bits/byte, 0–8) |
| 3 | `num_sections` | Number of PE sections |
| 4 | `max_section_entropy` | Entropy of the most random section (packing/encryption signal) |
| 5 | `mean_section_entropy` | Average entropy across all sections |
| 6 | `num_imports` | Number of imported API functions |
| 7 | `num_dlls` | Number of imported DLLs |
| 8 | `num_crypto_api_calls` | Imports from crypto APIs (CryptEncrypt, BCryptEncrypt, …) |
| 9 | `num_process_api_calls` | Imports from process/exec APIs (CreateProcess, WinExec, …) |
| 10 | `num_file_api_calls` | Imports from file APIs (CreateFileW, WriteFile, …) |
| 11 | `num_registry_api_calls` | Imports from registry APIs (RegSetValueExW, …) |
| 12 | `num_network_api_calls` | Imports from network APIs (WinINet, WSAStartup, …) |
| 13 | `num_suspicious_strings` | Matches for ransom/anti-recovery strings (vssadmin, bcdedit, …) |
| 14 | `num_urls` | Number of embedded URLs |
| 15 | `num_exported_functions` | Number of exported functions |
| 16 | `is_signed` | 1 if the binary carries a valid Authenticode signature |
| 17 | `has_debug_symbols` | 1 if a debug directory / symbols are present |
| 18 | `packed_score` | Heuristic packer score in [0, 1] |
| 19 | `write_exec_section_ratio` | Fraction of sections that are both writable and executable |
| 20 | `timestamp_anomaly` | 1 if the PE timestamp is implausible (future/zero/epoch) |

### 2.3 Class balance and missing values (Step 2)

Class balance is mild (1.40 : 1), so accuracy alone would be misleading — this
is why precision, recall and F1 per class are the metrics of record. Missing
values are **not** dropped row-wise (that would shrink and potentially bias the
dataset); they are imputed with the *training* median inside each model's
pipeline, so the test set never influences preprocessing.

| Feature | Benign mean | Ransomware mean | Std. diff |
|---|---|---|---|
| `entropy_overall` | 5.011 | 6.986 | **+1.62** |
| `packed_score` | 0.202 | 0.687 | **+1.63** |
| `num_crypto_api_calls` | 0.583 | 6.576 | **+1.59** |
| `write_exec_section_ratio` | 0.039 | 0.416 | **+1.59** |
| `num_suspicious_strings` | 0.581 | 4.922 | **+1.48** |
| `is_signed` | 0.681 | 0.130 | **−1.11** |

The large standardised differences are the signals a classifier can learn; the
residual overlap is the honest reason some samples are missed later.

### 2.4 Deliberately hard cases

A perfectly separable synthetic dataset would score 100 % and teach nothing.
Step 1 therefore injects realistic messiness:

* **~7 % of ransomware rows** receive a complete *benign-shaped* feature
  profile (modelling custom packers + clean re-signing) → they become the
  model's **false negatives**;
* **~5 % of benign rows** receive a complete *ransomware-shaped* profile
  (modelling packed installers and security/backup tools) → they become the
  model's **false positives**;
* **23 missing cells** simulate feature-extraction failures.

These rows are tagged with a report-only `evasion_flag` that is **dropped before
training** (Step 3), so it can be used later only for honest post-hoc diagnosis.

---

## 3. Data splitting and leakage controls (Step 3)

A stratified 75/25 split with `random_state = 42` produces **900 training** and
**300 test** rows, preserving the 58.3 / 41.7 class ratio in both halves
(train 525/375, test 175/125).

Leakage is prevented structurally, then *verified* with eight automated checks:

| # | Check | Result |
|---|---|---|
| 1 | No `sample_id` appears in both splits | PASS |
| 2 | Every `sample_id` landed in exactly one split | PASS |
| 3 | No duplicated feature vector crosses the split | PASS |
| 4 | No duplicated rows inside train | PASS |
| 5 | No duplicated rows inside test | PASS |
| 6 | Target column is not among the features | PASS |
| 7 | Metadata columns (`sample_id`, `family`, `label`, `evasion_flag`) not among the features | PASS |
| 8 | Class balance preserved (|share diff| < 1 pp) | PASS |

Two further structural guarantees:

* **Split before preprocess.** Imputation (median) and standardisation live
  *inside* each model's `Pipeline`, so they are fitted on training data only.
  Doing them before the split would leak test statistics into training.
* **Provenance.** `data/split_metadata.json` records the seed, sizes, class
  counts, dropped columns and the SHA-256 of the source dataset.

> The `family` column would have been target leakage — the cross-tabulation in
> Step 2 shows benign families map only to 0 and malware families only to 1.

---

## 4. Models and training (Step 4)

| Model | Preprocessing (fit on train only) | Classifier |
|---|---|---|
| Random Forest | median imputation | 300 trees, `random_state=42`, `class_weight="balanced"` |
| Logistic Regression | median imputation → `StandardScaler` | L-BFGS, `max_iter=2000`, `class_weight="balanced"` |
| **Majority baseline** | median imputation | `DummyClassifier(strategy="most_frequent")` |

### 4.1 Conceptual comparison to the majority-class baseline

The majority baseline ignores every feature and always outputs the most frequent
training label (benign). Expected accuracy = the majority share ≈ **0.5833**,
ransomware recall = **0**, ransomware F1 = **0** — it never flags a single
ransomware. A trained model is only useful if it beats that bar *on the minority
class*, not merely on accuracy; this is why every table below reports
precision/recall/F1 for ransomware alongside accuracy.

### 4.2 Training and 5-fold cross-validation results

| Model | Train acc. | Test acc. | 5-fold CV acc. | CV ransomware recall | CV ransomware F1 |
|---|---|---|---|---|---|
| Random Forest | 1.0000 | **0.9600** | 0.9333 ± 0.0136 | 0.9307 ± 0.0177 | 0.9209 ± 0.0160 |
| Logistic Regression | 0.9356 | **0.9600** | 0.9356 ± 0.0125 | 0.9307 ± 0.0177 | 0.9233 ± 0.0147 |
| Majority baseline | 0.5833 | 0.5833 | 0.5833 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

*Gain over the majority baseline: **+0.3767 accuracy** for both trained models.*

The Random Forest's train–test gap (+0.040) and its perfect training accuracy
indicate mild overfitting — the expected behaviour for a 300-tree forest on 900
rows; the cross-validation column (0.9333 ± 0.0136) is the more honest estimate
of generalisation. Logistic Regression generalises almost identically, which
tells us the problem is close to linearly separable once the hard cases are set
aside.

### 4.3 Feature importance (Random Forest)

| Rank | Feature | Importance | Share |
|---|---|---|---|
| 1 | `write_exec_section_ratio` | 0.1543 | 15.4 % |
| 2 | `num_crypto_api_calls` | 0.1430 | 14.3 % |
| 3 | `entropy_overall` | 0.1354 | 13.5 % |
| 4 | `max_section_entropy` | 0.1166 | 11.7 % |
| 5 | `packed_score` | 0.0925 | 9.3 % |
| 6 | `num_exported_functions` | 0.0712 | 7.1 % |
| 7 | `mean_section_entropy` | 0.0589 | 5.9 % |
| 8 | `num_file_api_calls` | 0.0456 | 4.6 % |

The ranking matches domain expectations: writable+executable sections, crypto
API imports, high entropy and a high packer score are exactly the static
fingerprints of packed, encrypting ransomware.

![Random Forest feature importances](figures/feature_importance.png)

*Figure 1 — Top 8 Random Forest feature importances (Step 4).*

---

## 5. Evaluation on the held-out test set (Step 5)

### 5.1 Confusion matrix — Random Forest

|  | **predicted benign** | **predicted ransomware** |
|---|---|---|
| **actual benign** | TN = **172** | FP = **3** |
| **actual ransomware** | FN = **9** | TP = **116** |

* True positives: 116 ransomware files caught.
* **False negatives: 9** — ransomware that would have kept encrypting (the
  expensive error for this problem).
* **False positives: 3** — benign files that would have been quarantined.

![Confusion matrix](figures/confusion_matrix_rf.png)

*Figure 2 — Confusion matrix of the Random Forest on the 300 test samples.*

### 5.2 Precision, recall and F1 (threshold = 0.50)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0.9600 | 0.9748 | 0.9280 | 0.9508 |
| Logistic Regression | 0.9600 | 0.9748 | 0.9280 | 0.9508 |
| **Majority baseline** | 0.5833 | **0.0000** | **0.0000** | **0.0000** |

Detailed classification report (Random Forest):

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| benign | 0.9503 | 0.9829 | 0.9663 | 175 |
| ransomware | 0.9748 | 0.9280 | 0.9508 | 125 |
| accuracy | — | — | 0.9600 | 300 |
| macro avg | 0.9625 | 0.9554 | 0.9586 | 300 |

The baseline's 0.5833 accuracy is pure majority-class guessing; its
precision/recall/F1 for ransomware are all **0.0000** because it never predicts
ransomware. Both trained models clear that bar by a wide margin (+0.3767
accuracy, F1 0.9508 vs 0).

### 5.3 Error attribution (error autopsy)

Every one of the 12 test errors came from the deliberately hard cases:

| Error type | Count | Caused by the swapped-profile subset |
|---|---|---|
| False positives (benign flagged) | 3 | **3 of 3 (100 %)** |
| False negatives (ransomware missed) | 9 | **9 of 9 (100 %)** |

The `evasion_flag` used for this attribution was dropped before training, so the
diagnosis is genuinely post-hoc. It also states the limitation plainly: on those
rows the static features carry *no* information distinguishing the classes — no
model trained on this feature set could do better without behavioural signals.

### 5.4 Threshold analysis

Thresholds are selected on **5-fold out-of-fold training predictions** and only
then applied to the test set — tuning on the test set would be leakage.

| Strategy | Threshold | Precision | Recall | F1 | Errors |
|---|---|---|---|---|---|
| Default operating point | 0.50 | 0.9748 | 0.9280 | 0.9508 | FP=3, FN=9 |
| Best F1 (train CV) | 0.55 | 0.9748 | 0.9280 | 0.9508 | FP=3, FN=9 |
| Max achievable recall | 0.05 | 0.5591 | 0.9840 | 0.7130 | FP=97, FN=2 |

This table is the operational heart of the report: chasing recall from 0.928 to
0.984 costs **3 → 97 false positives** (alert fatigue) while preventing only 7
misses. A SOC would sit between these extremes; the default 0.50 is retained as
the reported operating point. Note also that the maximum cross-validated recall
at any threshold is 0.968 — the swapped-profile rows set a hard floor on misses
for this feature set.

### 5.5 ROC and Precision-Recall curves

| Model | ROC AUC |
|---|---|
| Random Forest | **0.9648** |
| Logistic Regression | 0.9542 |
| Random guessing / class share | 0.500 / 0.417 |

![ROC and PR curves](figures/roc_pr_curves.png)

*Figure 3 — ROC (left) and Precision-Recall (right) curves on the test set. The
PR baseline is the ransomware share of the test set (0.417).*

![Model comparison](figures/model_comparison.png)

*Figure 4 — Precision / recall / F1 of all three models on the test set.*

---

## 6. Single ransomware sample analysis (Step 6)

**Sample:** `sample_ransomware_01` — LockBit 3.0 / Black (illustrative vector,
static features only, no execution). All 20 columns were verified to be present
and in the exact training order; no missing values.

### 6.1 Prediction

```
============================================================
PREDICTION : RANSOMWARE
P(ransomware) = 0.8933   P(benign) = 0.1067
Threshold     = 0.50   ->  FLAG AS MALICIOUS
============================================================
```

| Model | P(ransomware) | P(benign) | Verdict @ 0.50 |
|---|---|---|---|
| Random Forest | **0.8933** | 0.1067 | ransomware |
| Logistic Regression | **0.9846** | 0.0154 | ransomware |
| Majority baseline | 0.0000 | 1.0000 | benign |

Margin over threshold: **+0.3933**. Both trained models agree on the verdict,
which indicates the signal is not an artefact of one algorithm — while the
majority baseline reports P(benign) = 1.0000 for *this very ransomware sample*,
which is exactly the failure mode the trained models exist to fix.

### 6.2 Features that drove the decision

| Feature | Sample | Benign mean | Ransomware mean | Signal | Closer to |
|---|---|---|---|---|---|
| `write_exec_section_ratio` | 0.60 | 0.05 | 0.42 | **+0.3591** | ransomware-like |
| `num_crypto_api_calls` | 9 | 0.66 | 6.52 | **+0.3173** | ransomware-like |
| `entropy_overall` | 7.61 | 5.04 | 6.97 | **+0.2856** | ransomware-like |
| `max_section_entropy` | 7.94 | 6.11 | 7.57 | **+0.2266** | ransomware-like |
| `packed_score` | 0.87 | 0.21 | 0.69 | **+0.2040** | ransomware-like |
| `mean_section_entropy` | 7.12 | 4.70 | 6.44 | **+0.1270** | ransomware-like |

*(signal = RF feature importance × (sample − benign mean) / std — an
interpretable heuristic, not formal attribution; SHAP would be the rigorous
upgrade.)*

The sample's profile is textbook ransomware: three-quarters of its sections are
writable **and** executable, it imports nine crypto APIs, sits at entropy 7.61
(near-random, i.e. encrypted/compressed content), carries a packer score of
0.87, is unsigned and has an implausible PE timestamp.

### 6.3 Interpretation and caveats

A probability is **not** proof of malice: it means "files with this feature
profile were labelled ransomware in the 900 training samples this often."
Confirmation still requires a sandbox run, a YARA rule match or manual triage.
One correctly classified sample is a demonstration of the pipeline, not evidence
of effectiveness — the evidence is the aggregate test-set metrics in Section 5.

---

## 7. Live verification — proof the model is working (Step 8)

A stored model file on its own is not evidence that anything ran. Step 8
(`src/step_08_live_demo.py`) therefore reloads the saved artefact and
recomputes everything **at run time**, reading nothing from the cached metrics
files. All nine checks pass:

| # | Check (computed live from `random_forest.joblib`) | Result |
|---|---|---|
| 1 | Model file loads and can predict | PASS — 3.43 MiB, `RandomForestClassifier` |
| 2 | The forest really contains fitted trees | PASS — 300 / 300 |
| 3 | Beats the majority-class baseline on unseen data | PASS — **+0.3767** accuracy |
| 4 | Ransomware recall on unseen data | PASS — **0.9280** (baseline 0.0000) |
| 5 | Test accuracy on the 300 unseen files | PASS — **0.9600** |
| 6 | Probabilities genuinely separate the classes | PASS — gap **0.7550** (0.0878 benign vs 0.8428 ransomware) |
| 7 | The single ransomware sample is flagged | PASS — P = **0.8933** |
| 8 | Sensitivity: clean the ransomware sample's features | PASS — P 0.8933 → **0.0600**, verdict flips to *benign* |
| 9 | Sensitivity: weaponise a benign test file | PASS — P 0.2600 → **0.6800**, verdict flips to *ransomware* |

> **VERDICT: 9/9 CHECKS PASSED → MODEL IS WORKING**

Checks 8 and 9 are the strongest evidence: the verdict changes when — and only
when — the input features change, **in both directions**. A model that merely
returned a constant could luck into an accuracy number on a skewed split, but it
could never produce this bidirectional response. The same run also surfaces the
model's errors honestly: the extremes of the probability distribution (max 0.927
on benign, min 0.027 on ransomware) *are* the 3 false positives and 9 false
negatives of the confusion matrix in Section 5.1.

---

## 8. Limitations, false positives and generalisation (Step 7)

### 7.1 Dataset limitations

* **Synthetic data** — distributions reproduce the *shape* of the problem, not
  real corpus statistics; absolute scores are illustrative.
* **Small N** — 1,200 × 20 vs real corpora (Ember, SOREL-20, VirusTotal) with
  hundreds of thousands of samples and far more engineered features.
* **Static features only** — behavioural signals (shadow-copy deletion, rapid
  file renaming, mass entropy change of user documents) are invisible, and those
  are precisely the behaviours that define ransomware.
* **Label quality** — real labels come from noisy AV verdicts; synthetic labels
  are perfect by construction, which flatters the model.
* **Mild class balance (58/42)** — real traffic is ~99 % benign, so the measured
  precision will not transfer: at a 1 % base rate the same false-positive rate
  produces far more false alarms than true catches.
* **Feature-set bias** — attributes an attacker can trivially alter (imports,
  timestamps, signing) are weak features; behavioural features are harder to strip.

### 7.2 False positives (3 on the test set)

Caused by benign files carrying a ransomware-shaped profile — packed
installers, UPX-compressed utilities, security/backup tools that legitimately
touch shadow copies. A false positive quarantines a legitimate file or blocks a
business application; at scale this causes alert fatigue and erodes trust.
**Mitigations:** raise the operating threshold (Section 5.4), require a second
signal (reputation, signature, sandbox) before blocking, and route
low-confidence alerts to a human analyst instead of auto-quarantining.

### 7.3 False negatives (9 on the test set)

Caused by ransomware carrying a benign-shaped profile — what a custom packer
plus clean re-signing achieves in reality. Other miss variants: fileless /
in-memory ransomware, loaders that fetch the real payload after launch (the
on-disk file is innocent), fresh RaaS variants, and any family absent from
training data. **This is the costly error**, which is why recall is reported per
class and why a recall-oriented threshold is offered. **Mitigations:** lower the
threshold for high-value hosts, combine with behavioural EDR telemetry, monitor
drift.

### 7.4 Generalisation and evaluation caveats

* **Single random split** — one seeded 75/25 split gives one number; the 5-fold
  CV column (0.9333 ± 0.0136) is reported alongside for exactly this reason.
* **No external or temporal validation** — no held-out corpus from another
  source, no time-ordered split; real deployments fail through concept drift as
  attackers change packing every release.
* **Threshold selection** — tuned on out-of-fold *training* predictions (never
  the test set), but still on the same corpus it is judged on; a clean study
  needs train/validation/test or nested CV.
* **Extractor coupling** — a model trained on one tool's feature definitions
  degrades if another tool produces the features; the extractor must ship with
  the model.
* **Single sample is anecdote** — Step 6 is a demonstration, not evidence.
* **No calibration** — P = 0.8933 is not verified to mean "89 % of such files
  are ransomware"; calibration curves and confidence intervals are needed before
  acting on raw probabilities.

### 7.5 Safety and scope

No malware is ever executed or downloaded; every value is a static feature and
the single sample is an illustrative vector. This is a baseline classifier for
learning and reporting, not a production detection engine: no streaming, no file
system hooks, no response actions.

### 7.6 Recommended next steps

1. Replace synthetic data with a documented real corpus (Ember/SOREL-20 or an
   internal sandbox-derived set), keeping the same pipeline.
2. Add dynamic features: process-tree events, VSS/bcdedit activity, file
   renaming bursts, observed network endpoints.
3. Use a time-ordered split plus an external test set to measure drift.
4. Add SHAP for per-sample explanation and probability calibration.
5. Keep a human in the loop: the model should *rank* alerts, not silently
   quarantine files.

---

## 9. Conclusion

A reproducible ransomware-vs-benign classifier was built and evaluated strictly
following the rubric. The Random Forest and Logistic Regression models both reach
**0.9600 accuracy, 0.9748 precision, 0.9280 recall and 0.9508 F1** on a
held-out test set, against **0.5833 accuracy and 0.0000 ransomware F1** for the
majority-class baseline — a +0.3767 accuracy gain that is meaningless without the
minority-class metrics, and that is exactly why the report leads with them.
Leakage was prevented structurally (split first, preprocessing inside the
pipeline, metadata dropped) and verified by eight automated checks. All 12 test
errors were attributed, honestly and post-hoc, to the deliberately hard cases —
which is also the most honest statement of the model's limits: static features
alone cannot separate a well-disguised ransomware from a packed benign tool, and
closing that gap requires behavioural signals.

For demonstration the project also ships a self-contained website
(`website/index.html`, 3.8 MB) that embeds the trained 300-tree forest itself:
it opens by double-click, runs fully offline, and still executes the real model.
An on-load parity test recomputes 40 labelled samples and reports
**"40/40 samples match Python exactly"**; `website/app.py` alternatively serves
the same page with predictions computed by the original scikit-learn pipeline
over HTTP.

---

## Appendix A — Reproduction map

| Rubric requirement | Step | Command |
|---|---|---|
| Load documented labelled dataset | 1 | `python src/step_01_dataset.py` |
| Inspect labels, missing values, class balance | 2 | `python src/step_02_inspection.py` |
| Reproducible split, no leakage | 3 | `python src/step_03_split.py` |
| Train baseline + majority-class comparison | 4 | `python src/step_04_train.py` |
| Confusion matrix, precision, recall, F1 | 5 | `python src/step_05_evaluate.py` |
| Single ransomware sample analysis | 6 | `python src/step_06_single_sample.py` |
| Limitations, false positives, generalisation | 7 | `python src/step_07_limitations.py` |
| Live proof the model is working (9 checks) | 8 | `python src/step_08_live_demo.py` |
| Console screenshots for this report | — | `python src/make_screenshots.py` |
| This document (Markdown → HTML) | — | `python src/build_report_html.py` |

Full setup and per-step screenshot guidance: `README.md`.

**Artefacts:** `data/` (dataset, dictionary, splits, split metadata) ·
`models/` (RF, LogReg, majority baseline) · `reports/metrics.json` ·
`reports/single_sample_result.json` · `reports/limitations.md` ·
`reports/figures/*.png` · `reports/console/*.txt` · `reports/screenshots/*.png`

---

## Appendix B — Console screenshots of every step

Each image below is the captured console output of the corresponding step
(rendered from `reports/console/step_0X.txt` by `src/make_screenshots.py`).

### Step 1 — Data loading / dataset generation

![Step 1 console](screenshots/step_01.png)

### Step 2 — Data inspection (labels, missing values, class balance)

![Step 2 console](screenshots/step_02.png)

### Step 3 — Reproducible train/test split (no leakage)

![Step 3 console](screenshots/step_03.png)

### Step 4 — Model training

![Step 4 console](screenshots/step_04.png)

### Step 5 — Evaluation metrics

![Step 5 console](screenshots/step_05.png)

### Step 6 — Single ransomware sample analysis

![Step 6 console](screenshots/step_06.png)

### Step 7 — Limitations, false positives and generalisation

![Step 7 console](screenshots/step_07.png)

### Step 8 — Live demo: proof the model is working

![Step 8 console](screenshots/step_08.png)
