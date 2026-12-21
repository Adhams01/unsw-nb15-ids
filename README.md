# Network Intrusion Detection on UNSW-NB15

A supervised study on the official UNSW-NB15 benchmark: five classifiers,
a majority-voting committee, score-level fusion with a validation-tuned
threshold, explainability, error analysis and a 10-class attack-family
extension. Team Masters: Adham Sobhy (lead), Mohamed Maged, Yassin Sameh,
Yassin Farrag.

## Quick start

```bash
pip install -r code/requirements.txt   # once (Python 3.13.1)
python code/pipeline.py              # reproduces every reported number (~25 min)
python code/demo.py                  # live committee demo on real test flows
python code/errors.py                # missed attacks / false alarms by family
python code/gui.py                   # desktop app (or double-click launch_gui.bat)
```

`python code/pipeline.py` is the one command that reproduces the main
result: it trains the committee, tunes thresholds on a validation split,
scores the locked test set once, and writes metrics, tables, charts and
saved models under `results/`.

### Desktop app

`python code/gui.py` opens a PySide6 console with a dashboard (KPIs, model
comparison, decision workflow), an Analyze Flow page (enter one row, see all
five model scores/votes and both verdicts), My CSVs (run the same pipeline on
your own train/test files), plus Charts, Tables, Error Analysis,
Explainability and a Run Pipeline page with live stage progress.

## Data

Source: the official UNSW-NB15 release
(<https://research.unsw.edu.au/projects/unsw-nb15-dataset>). The CSVs are too
large for git, so they are not in the repo — download them and place them in
`data/Training and Testing Sets/`:

| File | Rows | Role |
|---|---|---|
| `UNSW_NB15_training-set.csv` | 175,341 | training partition |
| `UNSW_NB15_testing-set.csv` | 82,332 | locked test partition |

Each CSV has 45 columns: `id`, `attack_cat`, `label`, and 42 model inputs
(3 categorical: proto, service, state; 39 numeric). Task: binary
classification, **positive class = attack** (`label` = 1). `attack_cat` gives
the 10-class multiclass extension.

**Known split limitation:** the official release is not perfectly disjoint —
1,302 feature vectors appear in both files, touching 8,541 test rows (10.4%).
We disclose this and also report overlap-free metrics (section below).

## Folder guide

```
├── code/                  all Python source (flat modules, import each other)
│   ├── config.py         paths, seed, model settings - single source of truth
│   ├── data.py           loading + schema, label, missing-value and overlap checks
│   ├── features.py       leakage-safe preprocessing (fit on fit split only)
│   ├── models.py         the five classifiers + score helpers
│   ├── train.py          fitting with the k-NN practicality cap
│   ├── metrics.py        binary + multiclass metric definitions
│   ├── evaluate.py       train + score the test set once
│   ├── ensembles.py      majority voting (3/5) + score fusion + vote helpers
│   ├── tuning.py         validation-only threshold selection + bootstrap CI
│   ├── explain.py        RF importance, permutation importance, LR coefficients
│   ├── multiclass.py     attack_cat extension (10 classes)
│   ├── committee.py      save/load the trained committee for the demo
│   ├── charts.py         every figure the report/deck uses
│   ├── errors.py         misses/false alarms by family and vote band
│   ├── demo.py           live voting demo on real test flows
│   ├── make_report_figures.py  confusion matrix + PR curve for the report
│   ├── gui.py            PySide6 Qt desktop console
│   ├── gui_widgets.py    Qt theme, cards, tables and chart widgets
│   ├── gui_charts.py     on-demand matplotlib figures for the console
│   ├── gui_session.py    project/custom data session, scoring, explanations
│   ├── pipeline.py       main() - runs every stage in order
│   └── requirements.txt  pinned dependencies
├── results/              generated outputs (gitignored, reproducible)
│   ├── charts/  tables/  metrics/  models/
├── data/                 dataset CSVs (gitignored - see Data section)
├── .gitignore
└── README.md
```

## What the pipeline does

1. Loads the official train/test split with asserts on row counts, binary
   labels, missing values and schema.
2. Splits train stratified into **fit (80%, 140,272 rows)** and
   **validation (20%, 35,069 rows)** before anything is fitted.
3. Fits one-hot encoding (proto, service, state) and standardisation on the
   fit split only, then applies them to validation and test — no leakage.
4. Trains five classifiers: Logistic Regression, k-NN (k=5), Linear SVM,
   Decision Tree, Random Forest.
5. Tunes every threshold on validation (F1-maximising grid 0.05–0.95) and
   freezes the detector choice; the test set is scored exactly once after.
6. Evaluates majority voting (≥3 of 5) and score fusion (mean of the five
   attack scores) as committee alternatives.
7. Recomputes test metrics with the 8,541 overlapping rows removed.
8. Runs explainability (RF importance, permutation importance, LR
   coefficients) and error analysis by attack family.
9. Extends all five models to the 10-class `attack_cat` task.
10. Saves the committee to `results/models/` for the demo and GUI.

## Headline results (locked test set, thresholds frozen on validation)

FN/FP are raw counts on 82,332 test flows (45,332 attacks / 37,000 normal).

| Detector (threshold) | Accuracy | Precision | Recall | F1 | ROC-AUC | FN | FP |
|---|---|---|---|---|---|---|---|
| Logistic Regression (0.56) | 81.3% | 76.0% | 96.5% | 85.0% | 0.955 | 1,607 | 13,791 |
| k-NN (k=5) (0.21) | 82.1% | 75.9% | 98.9% | 85.9% | 0.930 | 514 | 14,212 |
| Linear SVM (0.54) | 81.3% | 75.8% | 96.8% | 85.0% | 0.954 | 1,469 | 13,966 |
| Decision Tree (0.41) | 85.4% | 79.8% | 98.4% | 88.1% | 0.974 | 736 | 11,259 |
| **Random Forest (0.53)** | **87.4%** | **82.1%** | **98.5%** | **89.6%** | **0.982** | **687** | **9,708** |
| Score Fusion (0.55) | 85.6% | 80.1% | 98.3% | 88.3% | 0.977 | 768 | 11,048 |
| Majority Voting (3/5) | 82.6% | 76.3% | 99.1% | 86.2% | – | 425 | 13,938 |

**Selected on validation: Random Forest @ 0.53** (val F1 0.9709 vs fusion
0.9660). RF beats fusion on every test metric — the committee's value is the
tunable operating point, not raw accuracy. Bootstrap 95% F1 CI: 89.4–89.8%.

Operating-point alternatives on the fusion score: 0.50 → recall 99.0%;
0.55 → recall 98.3%; safety-first 0.16 (precision ≥ 0.80 on validation) →
recall 99.99% (3 missed attacks here — not a guarantee on new traffic) at
15,759 false alarms.

Overlap-free check (73,791 rows kept): RF F1 88.4% / recall 98.2% — the
ranking does not change.

Multiclass (10 classes, macro-F1): best is Decision Tree 0.488; the committee
does **not** beat the best single model on rare families — stated honestly.

## Reproducibility

- Fixed seed `42` (`code/config.py`) for every split, model, subsample and
  bootstrap.
- `results/metrics/run_metadata.json` records Python/sklearn/pandas/numpy
  versions, dataset shapes and timings.
- Every reported number was verified against the JSON/CSV artifacts produced
  by `python code/pipeline.py` from the tagged commit.
- Known limitations: k-NN trained on a 50k-row subsample; LinearSVC score is
  a sigmoid of its margin, not a probability; rare multiclass families have
  almost no training support; 2015 testbed traffic, not a live network; the
  official split overlap described above.

### Slide/result traceability

| Slide result | Artifact | Producing code |
|---|---|---|
| Dataset and schema | `data/Training and Testing Sets/*.csv` | `code/data.py`, `code/features.py` |
| Model metrics, ROC, PR | `results/metrics/metrics_summary.json` | `code/evaluate.py`, `code/metrics.py`, `code/ensembles.py` |
| Threshold and reliability | `results/metrics/threshold_tuning.json` | `code/tuning.py` |
| Errors and analyst impact | `results/metrics/error_analysis.json` | `code/errors.py` |
| Feature drivers | `results/tables/*importance*.csv`, `lr_coefficients.csv` | `code/explain.py` |
| Figures | `results/charts/`, `submission/figures/` | `code/charts.py`, `code/make_report_figures.py` |

## AI use declaration

| Tool | Files | Purpose |
|---|---|---|
| Devin (Cognition), Factory Droid, Claude | `code/` | Organizing the code files; the desktop app (GUI); code comments; testing and fixing bugs; the launcher script; small repository cleanups; help with the GitHub repository; README files; organizing the folders |

All members used the same tools for the same kinds of help. The report,
slides and this README were written by the team; the AI tools assisted with
the Python code only. Every member must be able to explain any line of
`code/` at the viva, and the signed `AI_declaration.pdf` must match this
table.
