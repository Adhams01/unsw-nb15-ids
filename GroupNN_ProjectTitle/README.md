# Network Intrusion Detection with Machine Learning — UNSW-NB15

**Team Masters** — Adham Sobhy (lead), Maged, Yassin Sameh, Yassin Farrag
Coursework project, Machine Learning from a Security Perspective.

A supervised intrusion-detection study on the official UNSW-NB15 benchmark
split: five classifiers, a majority-voting committee, score-level fusion
with a validation-tuned threshold, explainable AI, error analysis and a
ten-class multiclass extension (nine attack categories plus Normal).

---

## 1. Quick start

```bash
pip install -r requirements.txt     # once (Python 3.13.1)
python code/pipeline.py              # main experiment and reported metrics
python code/demo.py                  # live committee demo on real test flows
python code/errors.py                # error breakdown by family / vote band
python code/gui.py                   # desktop app (everything from one window)
```

Or double-click **`launch_gui.bat`** (desktop app) or **`run_project.bat`**
(one-click menu for every stage).

### Desktop app

`python code/gui.py` (or `launch_gui.bat`) opens a PySide6 Qt console with:

- **Dashboard** - a focused hierarchy of fusion/voting KPIs, one live model
  comparison chart, the decision workflow, run context and explicit shortcuts
  to every other page. Every other page has a **Dashboard** back button.
- **Analyze Flow** - one-based row entry, one unbiased **Random row** button,
  all five model scores and votes, separate 3/5 majority and score-fusion
  verdicts, and immediate ground-truth/correctness feedback. A single row is
  correct or wrong; the dataset-level percentage error rate is on Error Analysis.
- **My CSVs** - choose your own train/test CSVs, train the same five-model
  committee, tune on a validation split, and analyze/chart your files. Model
  metrics, stage progress and run output remain visible across navigation. The
  run is mirrored to `results/user_run/`.
- **Charts** - an explicit **Generate chart** action builds figures from the
  active session's CSV rows and fitted scores; no saved PNG previews are
  loaded.
- **Tables** - native, searchable and sortable Qt tables for active-run
  metrics, metadata and test rows.
- **Error Analysis** - missed attacks/false alarms by family, vote bands,
  operating points, bootstrap CIs, dataset-level error rate, analyst guidance
  and failed-flow triage. Each table is labeled as a saved artifact or an
  on-demand calculation; triage rows reopen at their stable test-row index.
- **Explainability** - global RF/permutation/LR views plus per-flow permutation
  explanations for the fused committee, with the same row and ground-truth controls.
- **Run Pipeline** - a visual stage tracker with background execution and a
  persistent technical log. Results remain until you clear the displayed run
  result or start another run; clearing does not delete saved artifacts.

There is no separate About page: the dashboard carries the project context and
the run page carries provenance.

> **One command reproduces the main result:** `python code/pipeline.py`
> trains the committee, tunes the threshold on validation data, evaluates on
> the locked test set without using test labels for threshold selection, and
> writes every metric, chart and saved model under `results/`. Fixed seed `42`;
> deterministic behavior is covered by focused tests in `tests/test_core.py`.

In the submitted zip, the Python files are directly under `code/`. From the
extraction root, install with `pip install -r code/requirements.txt`, place the
CSVs in `data/Training and Testing Sets/`, and run `python code/pipeline.py`.
The repository command above is used when working directly in `code/`.
Expected pipeline outputs include `results/metrics/metrics_summary.json`,
`threshold_tuning.json`, `error_analysis.json`, `multiclass_summary.json`,
the CSV tables under `results/tables/`, figures under `results/charts/`, and
`results/models/committee_meta.joblib`. The demo prints 12 sampled flows with
separate majority-vote and score-fusion outcomes.

### Required submission layout

The zip must contain exactly the top-level files `report.pdf` (maximum four
pages), `slides.pptx`, `README.md`, and a signed `AI_declaration.pdf`, plus
`code/` containing the Python `.py` files and `requirements.txt`. Do not include
notebooks or a nested zip. `code/data/` is optional only when the dataset may be
redistributed and the zip size limit permits it; otherwise omit it and use the
download instructions in section 2. The report, slides, code, and README must
all come from the same tagged commit.

---

## 2. Data

Source: the official **UNSW-NB15** release by UNSW Canberra
(<https://research.unsw.edu.au/projects/unsw-nb15-dataset>).
The CSVs are **not** in this repository (too large for git). Place them in
`data/Training and Testing Sets/`. Each CSV has 45 columns: `id`, `attack_cat`,
`label`, and 42 model inputs (3 categorical and 39 numeric features):

| File | Rows | Role |
|---|---|---|
| `UNSW_NB15_training-set.csv` | 175,341 | training partition |
| `UNSW_NB15_testing-set.csv` | 82,332 | locked test partition |

Task: binary classification, **positive class = attack** (`label` = 1).
Secondary: `attack_cat` multiclass extension (10 classes).

**Known split limitation:** this official release is not perfectly disjoint.
The loader measures 1,302 shared model-feature rows (1.58% of the test set),
including 940 fully identical rows. It reports both counts and guards against
accidentally replaced files. Custom CSV runs reject cross-split feature
duplicates; only the two official files receive the documented exception.
Do not describe the split as completely leakage-free in the report.

---

## 3. Folder guide

```
├── code/                  all Python source (flat modules, import each other)
│   ├── config.py         paths, seed, model settings - single source of truth
│   ├── data.py           loading + schema, label, missing-value and overlap checks
│   ├── features.py       leakage-safe preprocessing (fit on train only)
│   ├── models.py         the five classifiers + score helpers
│   ├── train.py          fitting with the k-NN practicality cap
│   ├── metrics.py        binary + multiclass metric definitions
│   ├── evaluate.py       train + score the test set once
│   ├── ensembles.py      majority voting (3/5) + score fusion
│   ├── tuning.py         threshold sweep on validation + bootstrap CI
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
│   └── pipeline.py       main() - runs every stage in order
├── results/              generated outputs (gitignored, reproducible)
│   ├── charts/  tables/  metrics/  models/
├── data/                 dataset CSVs (gitignored - see section 2)
├── requirements.txt      pinned dependencies
├── .gitignore
└── README.md
```

Local AI-assisted drafts in `drafts/`, not part of the zip: `report_draft.docx`,
`slides_draft.docx`, `Team_Masters_Workload_Plan.docx`,
`AI_declaration_template.docx`, and `AI_declaration_template.pdf`. The instructor
message supplied by the user permits AI-assisted drafts only. The team must review,
complete, verify, and finalize the actual documents; do not submit the draft files
directly. `tests/` contains development regression tests. The
`GroupNN_ProjectTitle/` folder is a local staging area for the required zip layout,
not a submitted zip. It currently contains `README.md` and `code/`; the final
`report.pdf`, `slides.pptx`, and signed `AI_declaration.pdf` must be added by the team.
`code/data/` is omitted until dataset redistribution permission is confirmed.

---

## 4. What the pipeline does

1. Loads the official train/test split (175,341 / 82,332 rows) with asserts.
2. Fits one-hot encoding (proto, service, state) and standardisation
   **on training data only**. The official split's known row overlap is
   disclosed in section 2 rather than hidden.
3. Trains five classifiers: Logistic Regression, k-NN, Linear SVM,
   Decision Tree, Random Forest.
4. **Majority voting** — each model votes independently; ≥3 of 5 flags an
   attack.
5. **Score fusion** — the five attack scores are averaged into one
   confidence value.
6. **Explainability** — RF importance, permutation importance, LR
   coefficients.
7. **Threshold tuning** — a validation split carved from training data
   selects the operating point, recorded in `results/metrics/threshold_tuning.json`;
   the test set is never used to choose that threshold.
8. **Multiclass extension** — the same five models on `attack_cat`.
9. Saves the committee to `results/models/` for the live demo.
10. Exports every chart and metric under `results/`.

---

## 5. Headline results (official test set)

Single models and majority voting use their default decision rule. Score
fusion is shown at both the default 0.50 point and the validation-tuned 0.55
point; these are different operating points, not different datasets.

| Approach | Decision rule | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | score >= 0.50 | 75.4% | 97.2% | 84.9% | 0.956 |
| k-NN (k=5) | score >= 0.50 | 79.6% | 96.1% | 87.1% | 0.934 |
| Linear SVM | sigmoid margin >= 0.50 | 75.1% | 98.5% | 85.2% | 0.954 |
| Decision Tree | score >= 0.50 | 82.0% | 97.7% | 89.2% | 0.974 |
| Random Forest | score >= 0.50 | 81.1% | 98.9% | 89.1% | 0.982 |
| **Majority voting** | **at least 3 of 5 votes** | 77.0% | **99.1%** | 86.7% | – |
| Score fusion | mean score >= 0.50 | 77.9% | 98.9% | 87.2% | 0.977 |
| **Score fusion** | **mean score >= 0.55 (tuned)** | **80.3%** | **98.2%** | **88.3%** | **0.977** |

At the tuned 0.55 point, the confusion counts are TN 26,071, FP 10,929,
FN 818 and TP 44,514. Recommended operating point: **score fusion @ 0.55**,
with F1 88.3%, recall 98.2%, ROC-AUC 0.977 and bootstrap 95% F1 interval
88.2–88.5%. If missing an attack is unacceptable, majority voting gives
99.1% recall. The safety-first validation point (threshold 0.05) reaches
100% test recall but only 70.4% test precision (19,058 false alarms); its
0.80 precision floor was applied on validation data, not on the test set.

Multiclass (10 classes, macro-F1): best single Decision Tree 48.2%;
the committee does **not** beat it on rare families — stated honestly in
the report.

---

## 6. Reproducibility

- Fixed seed `42` (`code/config.py`) for every split, randomized model, subsample,
  bootstrap and GUI sample.
- `results/metrics/run_metadata.json` records Python/sklearn/pandas/numpy
  versions, dataset shapes, encoded feature count and timings.
- Pipeline metrics and figures are generated from `results/`. Report and slide
  drafts may be AI-assisted under the instructor's draft-only permission; the
  team must review, complete, verify, and approve the final documents and check
  them against those artifacts from the same tagged commit.
- Known limitations (stated in the report): k-NN trained on a 50k
  subsample; LinearSVC score is a sigmoid of its margin; rare multiclass
  families have almost no training support; dataset is 2015 testbed
  traffic; the official train/test partitions contain the overlap documented
  in section 2.

---

### Slide/result traceability

Use this mapping when preparing slides. Every slide result should cite the
artifact and Python code below. AI-assisted outlines are permitted for drafting
only; the team must review, complete, verify, and build the final slides.

| Slide result | Source data or artifact | Producing code |
|---|---|---|
| Dataset and schema | `data/Training and Testing Sets/*.csv` | `code/data.py`, `code/features.py` |
| Model metrics, ROC and PR | `results/metrics/metrics_summary.json` | `code/evaluate.py`, `code/metrics.py`, `code/ensembles.py` |
| Threshold and reliability | `results/metrics/threshold_tuning.json` | `code/tuning.py` |
| Errors and analyst impact | `results/metrics/error_analysis.json`, `results/tables/error_by_family.csv` | `code/errors.py` |
| Learned feature importance | `results/tables/rf_feature_importance.csv`, `results/tables/permutation_importance.csv`, `results/tables/lr_coefficients.csv` | `code/explain.py` |
| Pipeline figures | `results/charts/` | `code/charts.py` |
| Report confusion matrix and PR curve | Regenerate with `python code/make_report_figures.py` | `code/make_report_figures.py` |

Reproduce the main artifacts with `python code/pipeline.py`, then generate the
report figures with `python code/make_report_figures.py`.

### Tagged submission

After the final report, slides, code, and README are ready, commit them together,
tag the submitted commit as **submission**, push the commit and tag to GitHub,
and put that tag link in the report. The report, slides, code, repository, and
README must all come from that same tagged commit. Do not submit a tag that
points to a different working tree.

## 7. AI use declaration

| Tool | Files | Purpose |
|---|---|---|
| Devin (Cognition) | Earlier `code/`, internal-tool and scaffolding work | Existing development log; each member must verify the entry |
| Factory Droid (this session) | `code/`, `README.md`, the working documents in `drafts/`, generated report figures, and removed legacy/internal files | Code audit and repair, tests, documentation, repository organization, AI-assisted draft scaffolding, declaration template, figure generation and cleanup |

**Draft-only AI permission:** the instructor message supplied by the user allows
AI-assisted drafts so the team can make the final documents. The current report and
slide files are AI-assisted scaffolding, not final submission documents. The team
must review, complete, verify, and approve the final report and slides, ensure every
member can explain the AI-assisted code, and make this table and the signed
declaration match actual use. Factory Droid generated draft scaffolding in this
session; do not omit it from the declaration. Every member must be able to explain
any line of `code/` at the viva.

## 8. Details the team must supply

The brief contains fields that were not provided. Do not invent them:

- Group number, final project title, and the exact `GroupNN_ProjectTitle.zip` name.
- Late-submission penalty, zip size limit, dataset size limit, and course-template details.
- Instructor GitHub username and confirmation of collaborator access.
- Dataset redistribution permission and the final decision about `code/data/`.
- Final commit/tag URL, member names/IDs/contributions, related-work indexing evidence,
  actual AI-tool use, and every member's signature.
- Confirmation that each member presents and answers individual viva questions.
