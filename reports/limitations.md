# Limitations, false positives and generalisation

Measured metrics (from `reports/metrics.json`):

- false positives: **3**, false negatives: **9**
- ransomware recall: **0.9280**, precision: **0.9748**

## 1. Dataset limitations

- SYNTHETIC DATA. The 1,200 rows are generated from class-conditional distributions, not from real malware corpus statistics. They reproduce the *shape* of the problem (overlap, imbalance, missing cells) but not its exact difficulty, so absolute scores are illustrative only.
- SMALL N. 1,200 samples with 20 features is a classroom-scale dataset. Real corpora (VirusTotal, Ember, SOREL-20) carry hundreds of thousands of samples and many more engineered features.
- STATIC FEATURES ONLY. Everything is measured without executing the file. Behavioural signals -- shadow-copy deletion, rapid file renaming, mass entropy change of user documents -- are invisible here, and those are exactly the behaviours that define ransomware.
- LABEL QUALITY. In production, labels come from AV verdicts which are themselves noisy (family disagreements, false verdicts). A synthetic label is perfect by construction, which flatters the model.
- CLASS BALANCE IS MILD. About 58% benign / 42% ransomware. Real traffic is closer to 99% benign, so precision measured here will not transfer: at a 1% base rate the same false-positive rate produces far more false alarms than true catches.
- FEATURE-SET BIAS. 20 PE/import/entropy features were hand-picked. Any feature the attacker can trivially alter (imports, timestamps, signing) is a weak feature; behavioural features are harder to strip.

## 2. False positives (benign files flagged as ransomware)

- WHY THEY HAPPEN: Step 1 gave ~5% of benign rows an entire ransomware-shaped feature profile (modelled on packed installers, UPX-compressed utilities, and security/backup tools that legitimately touch shadow copies). The model cannot distinguish intent from static shape alone -- on the test set this produced the 3 false positives counted above, and all 3 came from that subset.
- CONSEQUENCE: a false positive quarantines a legitimate file or blocks a business application. At scale this causes alert fatigue and erodes trust in the tool.
- MITIGATION: raise the operating threshold (Step 5 shows the trade-off table), require a second signal (reputation, signature, sandbox) before blocking, and route low-confidence alerts to a human analyst instead of auto-quarantining.

## 3. False negatives (ransomware that gets missed)

- WHY THEY HAPPEN: Step 1 gave ~7% of ransomware rows an entire benign-shaped feature profile, mimicking what a custom packer plus a clean re-signing does to a real sample. Every one of the 9 false negatives on the test set came from that subset: statically, they are indistinguishable from benign files.
- OTHER MISS VARIANTS: fileless / in-memory ransomware, loaders that fetch the real payload after launch (the on-disk file is innocent), RaaS variants with fresh configurations, and any family absent from training data.
- CONSEQUENCE: the missed sample keeps encrypting. For ransomware this is the costly error, which is why recall is reported per class and why a recall-oriented threshold is offered in Step 5.
- MITIGATION: lower the threshold for high-value hosts, combine with behavioural EDR telemetry, and monitor the false-negative rate as families evolve.

## 4. Generalisation and evaluation caveats

- SINGLE RANDOM SPLIT. One seeded 75/25 split gives one number. Small changes in the seed can move metrics by a point or two; the 5-fold CV in Step 4 is reported alongside for exactly this reason.
- NO EXTERNAL OR TEMPORAL VALIDATION. There is no held-out corpus from a different source, and no time-ordered split. Real deployments fail through concept drift: attackers change their packing and imports every release, so yesterday's training data decays.
- THRESHOLD SELECTION. The threshold sweep in Step 5 is computed on out-of-fold TRAINING predictions (deliberately not on the test set), but it is still tuned on the same corpus it is judged on. A clean evaluation needs a three-way train/validation/test or nested CV.
- FEATURE-DISTRIBUTION SHIFT. A model trained on one extractor's definitions (e.g. how 'num_suspicious_strings' is counted) degrades if another tool produces the features. The extractor must ship with the model.
- SINGLE SAMPLE IS ANECDOTE. Step 6 analyses one illustrative vector. One correct prediction is a demonstration, not evidence of effectiveness -- the evidence is the aggregate test-set metrics in Step 5.
- NO CALIBRATION OR UNCERTAINTY. A probability of 0.94 is not verified to mean '94% of such files are ransomware'. Calibration curves and confidence intervals would be needed before acting on the raw number.

## 5. Safety and scope of this project

- NO MALWARE IS EVER EXECUTED OR DOWNLOADED. Every value is a static feature; the single sample in Step 6 is an illustrative vector stored in config.py.
- SCOPE. This is a baseline classifier for learning and reporting, not a production detection engine: no streaming, no file system hooks, no response actions.

## 6. Recommended next steps

- Replace the synthetic data with a documented real corpus (Ember/SOREL-20 or an internal sandbox-derived set) and keep the same pipeline.
- Add dynamic features: process-tree events, VSS/bcdedit activity, file renaming bursts, observed network endpoints.
- Use a time-ordered split plus an external test set to measure drift.
- Add SHAP for per-sample explanation, and calibration (Platt/isotonic) before trusting probabilities.
- Keep a human in the loop: the model should rank alerts, not silently quarantine files.
