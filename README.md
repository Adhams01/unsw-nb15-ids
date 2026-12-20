# Network Intrusion Detection with Machine Learning — UNSW-NB15

**Team Masters** — Adham Sobhy (lead), Maged, Yassin Sameh, Yassin Farrag
Coursework project, Machine Learning from a Security Perspective.

A supervised intrusion-detection study on the official UNSW-NB15 benchmark
split: five classifiers, a majority-voting committee, score-level fusion
with a validation-tuned threshold, explainable AI, error analysis and a
ten-family multiclass extension.

---

## 1. Quick start

```bash
pip install -r requirements.txt     # once (Python 3.13)
python src/pipeline.py              # THE command that reproduces the report
python src/demo.py                  # live committee demo on real test flows
python src/errors.py                # error breakdown by family / vote band
python src/gui.py                   # desktop app (everything from one window)
```

Or double-click **`launch_gui.bat`** (desktop app) or **`run_project.bat`**
(one-click menu for every stage).

### Desktop app

`python src/gui.py` (or `launch_gui.bat`) opens a customtkinter console with:

- **Dashboard** - fusion/voting KPIs, live figures (model comparison, confusion
  matrix, ROC, threshold tuning, family errors, feature importance), insights
  and an explainability/metadata summary.
- **Analyze Flow** - pick a real test flow, see all five model scores and votes,
  the 3/5 majority decision, the mean score against the tuned threshold, the
  ground truth after you reveal it, and a per-flow permutation explanation.
- **My Data** - choose your own train/test CSVs, train the same five-model
  committee, tune on a validation split, and analyze/chart your files. The run
  is mirrored to `results/user_run/`.
- **Charts** - figures are generated live from the active dataset (no saved
  PNGs); switch between the official results and your custom run.
- **Tables** - searchable, sortable browser for every metric table/JSON.
- **Error Analysis** - missed attacks/false alarms by family, vote bands,
  operating points, bootstrap CIs and an analyst read.
- **Explainability** - global RF/permutation/LR views plus per-flow permutation
  explanations for the fused committee.
- **Run Pipeline** - runs `pipeline.py` in a worker thread with stage progress,
  a live log and a results summary (optional multiclass extension).

There is no separate About page: the dashboard carries the project context and
the run page carries provenance.

> **One command reproduces the main result:** `python src/pipeline.py`
> trains the committee, tunes the threshold on validation data, evaluates
> once on the locked test set, and writes every metric, chart and saved
> model under `results/`. Fixed seed `42` — rerunning gives the same numbers.

---

## 2. Data

Source: the official **UNSW-NB15** release by UNSW Canberra
(<https://research.unsw.edu.au/projects/unsw-nb15-dataset>).
The CSVs are **not** in this repository (too large for git). Place them in
`data/Training and Testing Sets/`:

| File | Rows | Role |
|---|---|---|
| `UNSW_NB15_training-set.csv` | 175,341 | training partition |
| `UNSW_NB15_testing-set.csv` | 82,332 | locked test partition |

Task: binary classification, **positive class = attack** (`label` = 1).
Secondary: `attack_cat` multiclass extension (10 families).

---

## 3. Folder guide

```
├── src/                  all Python source (flat modules, import each other)
│   ├── config.py         paths, seed, model settings - single source of truth
│   ├── data.py           loading + sanity asserts (row counts, labels, no id overlap)
│   ├── features.py       leakage-safe preprocessing (fit on train only)
│   ├── models.py         the five classifiers + score helpers
│   ├── train.py          fitting with the k-NN practicality cap
│   ├── metrics.py        binary + multiclass metric definitions
│   ├── evaluate.py       train + score the test set once
│   ├── ensembles.py      majority voting (3/5) + score fusion
│   ├── tuning.py         threshold sweep on validation + bootstrap CI
│   ├── explain.py        RF importance, permutation importance, LR coefficients
│   ├── multiclass.py     attack_cat extension (10 families)
│   ├── committee.py      save/load the trained committee for the demo
│   ├── charts.py         every figure the report/deck uses
│   ├── errors.py         misses/false alarms by family and vote band
│   ├── demo.py           live voting demo on real test flows
│   ├── make_report_figures.py  confusion matrix + PR curve for the report
│   ├── gui.py            desktop console (customtkinter)
│   ├── gui_charts.py     on-demand matplotlib figures for the console
│   ├── gui_session.py    project/custom data session, scoring, explanations
│   └── pipeline.py       main() - runs every stage in order
├── results/              generated outputs (gitignored, reproducible)
│   ├── charts/  tables/  metrics/  models/
├── data/                 dataset CSVs (gitignored - see section 2)
├── requirements.txt      pinned dependencies
├── .gitignore
└── README.md
```

Local-only folders (not part of the tagged submission): `docs/`,
`presentation/`, `submission/`, `tools/`, `archive_old_code/`.

---

## 4. What the pipeline does

1. Loads the official train/test split (175,341 / 82,332 rows) with asserts.
2. Fits one-hot encoding (proto, service, state) and standardisation
   **on training data only** — no leakage.
3. Trains five classifiers: Logistic Regression, k-NN, Linear SVM,
   Decision Tree, Random Forest.
4. **Majority voting** — each model votes independently; ≥3 of 5 flags an
   attack.
5. **Score fusion** — the five attack scores are averaged into one
   confidence value.
6. **Explainability** — RF importance, permutation importance, LR
   coefficients.
7. **Threshold tuning** — a validation split carved from training data
   selects the operating point (0.55); the test set is never tuned on.
8. **Multiclass extension** — the same five models on `attack_cat`.
9. Saves the committee to `results/models/` for the live demo.
10. Exports every chart and metric under `results/`.

---

## 5. Headline results (official test set)

| Approach | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 75.4% | 97.2% | 84.9% | 0.956 |
| k-NN (k=5) | 79.6% | 96.1% | 87.1% | 0.934 |
| Linear SVM | 75.1% | 98.5% | 85.2% | 0.954 |
| Decision Tree | 82.0% | 97.7% | 89.2% | 0.974 |
| Random Forest | 81.1% | 98.9% | 89.1% | 0.982 |
| **Majority voting (3/5)** | 77.0% | **99.1%** | 86.7% | – |
| **Score fusion @ 0.55 (tuned)** | 80.3% | 98.2% | **88.3%** | 0.977 |

Recommended operating point: **score fusion @ 0.55** — F1 88.3%,
recall 98.2%, ROC-AUC 0.977 (bootstrap 95% CI 88.2–88.5% for F1).
If missing an attack is unacceptable, majority voting gives 99.1% recall.

Multiclass (10 families, macro-F1): best single Decision Tree 48.2%;
the committee does **not** beat it on rare families — stated honestly in
the report.

---

## 6. Reproducibility

- Fixed seed `42` (`src/config.py`) for every split, subsample and bootstrap.
- `results/metrics/run_metadata.json` records Python/sklearn/pandas/numpy
  versions, dataset shapes, encoded feature count and timings.
- All documents and figures are generated from `results/` — no number is
  typed by hand.
- Known limitations (stated in the report): k-NN trained on a 50k
  subsample; LinearSVC score is a sigmoid of its margin; rare multiclass
  families have almost no training support; dataset is 2015 testbed
  traffic.

---

## 7. AI use declaration

| Tool | Files | Purpose |
|---|---|---|
| Devin (Cognition) | `src/*.py`, `tools/*.py`, GUI, docs | Code assistance and document generation during development |

The **report PDF and viva slides are written by the team members
themselves**; AI was used for code and scaffolding only, per course rules.
Every member must be able to explain any line of `src/` at the viva.
