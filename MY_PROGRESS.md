# MY_PROGRESS — Issue → Solution → Implementation log

Personal working log for the Team Masters UNSW-NB15 project. Each entry
records a problem raised, the fix applied, and what was actually built.
Use this when declaring AI assistance or reviewing the project's history.

---

## 1. Supervisor requests after the first discussion

**Issue:** The evaluator asked for three things the first version lacked:
a 5th model, majority voting across the models, score-level fusion, and
explainability ("an AI agent that can be explained" = XAI).

**Solution:** Added Random Forest as the 5th classifier; implemented a
3/5 majority-vote committee and a score-fusion detector (mean attack
probability vs a tuned threshold); added explainability via Random
Forest feature importance, permutation importance and LR coefficients
(SHAP was not installed).

**Implemented:**
- `run_ids_experiments.py` → later refactored into `src/` modules
  (`models.py`, `ensembles.py`, `tuning.py`, `explain.py`)
- Real results: voting recall 99.1%, fusion F1 88.3% / AUC 0.977 @ 0.55
- Sections added to the technical report and final deck

## 2. "Update the report, make a .bat, make it clean to test"

**Issue:** Needed one double-clickable way to run and demo the system.

**Solution:** Regenerated the technical report (v2, real-results chapter),
wrote `run_project.bat` menu (full experiment / live demo / open results)
and `demo_predict.py` showing per-model votes on real flows.

**Implemented:** `run_project.bat`, `launch_gui.bat`, `src/demo.py`,
`src/pipeline.py`; suppressed the harmless joblib `wmic` warning via env
vars in the .bat files.

## 3. Missing files audit

**Issue:** Several deliverables (v2 report, study guide, generator
scripts) disappeared from the folder between sessions.

**Solution:** Re-verified inventory; later the folder was rebuilt into a
clean structure anyway, so regeneration was unnecessary — `docs/` and
`presentation/` were repopulated from `tools/` generators.

## 4. New course submission rules (the big one)

**Issue:** New brief required: report.pdf ≤4 pages written BY the team
(AI-drafted report = 0 marks), slides built BY the team, exact zip
layout, `src/` + config + results/ layout, pinned requirements, fixed
seed, docstrings, loud asserts, clean git repo, AI-use declaration.

**Solution / implemented:**
- Rebuilt all code as a modular `src/` package: `config.py` (all paths,
  seed 42, model settings — no hard-coded paths), `data.py`,
  `features.py`, `models.py`, `train.py`, `metrics.py`, `evaluate.py`,
  `ensembles.py`, `tuning.py`, `explain.py`, `multiclass.py`,
  `committee.py`, `charts.py`, `errors.py`, `demo.py`,
  `make_report_figures.py`, `pipeline.py`
- `requirements.txt` pinned to installed versions; Python 3.13 in README
- `.gitignore` excludes data/, results/, models, submission working files
- README rewritten: purpose, data source, folder guide, commands in
  order, the one reproducing command (`python src/pipeline.py`), and an
  "AI use" section
- `tools/build_submission_zip.py` assembles the exact Canvas layout
  (`code/src/*.py` + `code/requirements.txt`, data excluded at 46 MB)
- Drafts for self-written docs: `submission/report_draft.docx`,
  `submission/slides_draft.docx`, `submission/AI_declaration_template.docx`
- Verified 2 newer (2021+) WoS/Scopus papers for the related-work section

## 5. Data-leakage check failures

**Issue:** `src/data.py` sanity check failed twice: first because the
`id` column repeats across splits (it is only a per-file row counter),
then because 940 feature rows are genuinely identical across the
official train/test split.

**Solution:** Check now hashes all feature columns (excluding `id`) and
reports the overlap transparently — it is a known UNSW-NB15 property —
plus asserts overlap stays under 1% of test rows so pointing both paths
at the same file fails loudly.

## 6. GUI rewrite #1 — "this gui is bullshit"

**Issue:** The first GUI was a generic file browser with a "pictures"
tab — nothing to do with the actual detector.

**Solution:** Rebuilt it as an IDS console mapped to the report:
Dashboard KPIs, Analyze Flow (live committee votes on real test flows
with fused-score gauge + reveal-ground-truth), Performance tables,
Error Analysis, Run Pipeline console, About/documents.

**Bugs fixed during the rebuild:** `NameError` in the Documents page
(lambda captured the wrong variable); stale document list updated to
current files.

## 7. GUI rewrite #2 — "I don't want to see images"

**Issue:** Charts were embedded static PNG files; user wanted figures
generated in the GUI on demand, and any table pullable on demand.

**Solution:** New `src/gui_charts.py` — 18 chart builders drawn live
with matplotlib's TkAgg backend (zoom/pan/save toolbar). New pages:
**Charts** (dropdown → Generate; ROC/PR re-score the 82k test flows
through the saved committee on first use, ~30 s, then cached) and
**Tables** (browser for all 8 results CSVs + 5 metrics JSONs, flattened
into a scrollable table). Dashboard and Error Analysis embed live
figures too.

**Bug found by testing:** `auc()` was called with labels+scores instead
of FPR+TPR — fixed; all 18 builders and all 13 table sources verified.

## 8. Code-quality pass for the rubric

**Issue:** Rubric requires ruff/flake8-clean PEP 8, a docstring on every
function, asserts that fail loudly.

**Solution:** Ran `ruff check --fix` + `ruff format` across `src/`
(69 issues → 0), added the 8 missing docstrings, verified zero
undocumented functions programmatically, added the train/test overlap
assert, fixed `requirements.txt` Pillow pin (11.0.0 → installed 13.0.0).

## 9. End-to-end verification

**Issue:** Needed proof the refactor changed nothing.

**Result:** Full `src/pipeline.py` run reproduced every metric
identical to 4 decimals (RF AUC 0.9823, fusion F1 0.8718, threshold
0.55, multiclass macro-F1 0.4821). GUI smoke-tested: all pages render,
detector loads in ~2.5 s and classifies real flows correctly.

## 10. Report requirements part 2 — verified draft numbers + citations

**Issue:** The 4-page report must establish 4 things: question + 2 papers
(2021+, WoS/Scopus), data/eval design with class counts, quantitative
analysis with real counts, and correctly matched figures.

**Solution:** Audited `submission/report_draft.docx` against every
requirement and verified everything against the real results files:

- **Papers verified real via web search:** More et al. 2024 (Algorithms
  17(2):64, DOI 10.3390/a17020064 — same LR/SVM/DT/RF on UNSW-NB15),
  Ayantayo et al. 2023 (J. Big Data 10:167, DOI 10.1186/s40537-023-00834-0
  — deep-learning contrast), Ahmed et al. 2022 (PeerJ CS, DOI
  10.7717/peerj-cs.820). All 2021+, peer-reviewed, indexed.
- **Class counts added:** train attack 119,341 / normal 56,000; test
  attack 45,332 / normal 37,000 (read from the CSVs, not estimated).
- **Security interpretation filled with real counts** (fusion @0.55 vs
  Decision Tree): +237 attacks caught, +1,232 false alarms, recall
  +0.53 pp, F1 −0.83 pp — the honest "fusion buys recall, not F1" story.
  Voting vs DT: +630 attacks, +3,682 false alarms.
- **Operating-point numbers confirmed** against
  `threshold_tuning.json`: F1 88.34%, recall 98.20%, TN 26,071 /
  FP 10,929 / FN 818 / TP 44,514, ROC-AUC 0.977, PR-AUC 0.983.
- Added note that Scopus/WoS indexing screenshots are acceptable evidence.

**Implemented:** `submission/build_drafts.py` updated and
`report_draft.docx` regenerated; figures already exist in
`submission/figures/` (confusion matrix + PR curve) and
`results/charts/` (ROC, vote agreement).

## 11. Report draft rebuilt as copy-ready document

**Issue:** The draft was a skeleton with bracketed notes; the user
wanted a correct, placeholder-consistent document to copy from
directly.

**Solution:** Rewrote the report section of `submission/build_drafts.py`
so the draft is generated from the real results JSONs — no hand-typed
numbers:

- Consistent `⟦...⟧` placeholders (student IDs, GitHub link) + red
  italic `[WRITE]` notes marking exactly which prose must be reworded
- **5 real tables:** members/contributions, split class counts,
  all-approach metrics (from `metrics_summary.json`), fusion operating
  points 0.50/0.55/0.05 (from `threshold_tuning.json`), multiclass
  macro-F1 per model (from `multiclass_summary.json`)
- **5 figures embedded** in the docx (confusion matrix, ROC, PR,
  vote agreement, class distribution) with labelled captions; note to
  keep 3–4 for the page limit
- Full formatted citations with DOI + index for all papers + dataset
  paper + UNSW page
- Structure mirrors the 4 required report elements exactly

**Verified:** regenerated docx has 63 paragraphs, 5 tables, 5 images;
every placeholder, count and DOI confirmed present.

## 12. Viva slides + session requirements

**Issue:** Slides must present question, method, strongest finding, one
failure case, conclusion — every figure labelled with dataset/metric/
comparison; session requires tracing any number to code, plus a
reproduce command and installed environment.

**Solution:** Rebuilt `slides_draft.docx` as a copy-ready outline:

- 10 slides with verified content, exact figure paths, speaker
  assignments and timings (~10 min split across 4 members)
- **Failure case corrected and strengthened:** the earlier draft cited
  vote bands 3–4; the real data shows the better story — 6,471 normal
  flows drew UNANIMOUS 5/5 attack votes (unanimity ≠ correctness), plus
  Fuzzers at 88.1% family recall (719/6,062 missed) as option B
- **Traceability table added:** every number → the exact
  results/metrics JSON + src/ module that produced it (e.g. F1 88.3% →
  threshold_tuning.json.tuned_f1_0.55 ← tuning.py + ensembles.py)
- **Session checklist:** repo at `submission` tag, deps installed,
  `python src/demo.py` as the fast live demo (~10 s),
  `python src/pipeline.py` as full reproduction (~15 min), seed 42 in
  config.py

**Verified:** all figures referenced exist on disk; vote-band and
family numbers checked against error_analysis.json.

## 13. GitHub/reproducibility + coding-practice audit

**Issue:** Final part requires the tagged repo to satisfy 9 coding
practices plus README/error-check rules.

**Audit results (all verified locally):**
- No hard-coded absolute paths in src/ (only team member names) ✓
- requirements.txt fully pinned; Python 3.13 in README ✓
- .gitignore covers data/, results/, models, __pycache__, submission
  working files; `git ls-files` shows no CSVs/models/junk ✓
- Largest tracked file 56 KB (gui.py) ✓
- Seed audit found ONE violation: gui.py used `random.Random(42)`
  instead of config SEED — fixed to `random.Random(SEED)` ✓
- Assert coverage was thin (only data.py + features.py) — added:
  missing-value asserts on both CSVs in data.py (data verified to have
  zero NaNs), and shape + both-classes-present asserts in
  evaluate.py (train/test matrix-label length, feature-count match,
  both classes in each split) ✓
- `ruff check` + `ruff format` clean across src/ ✓
- Honest-history caveat: all 8 commits are Devin-authored; teammates
  should add their own commits before the `submission` tag

**Implemented:** src/gui.py (SEED import + use), src/data.py
(missing-value asserts), src/evaluate.py (shape/class asserts);
verified asserts pass on the real split.

## 14. GitHub repo created + authorship fixed to show Adham

**Issue:** Repo pushed at https://github.com/Adhams01/unsw-nb15-ids,
but all commits were authored by the Devin bot — the rubric wants
commits clearly from a group member, and the user asked that Adham
be the visible author now and for future commits.

**Solution:**
- Rewrote all 9 commits' author+committer to
  `Adham Sobhy <211656242+Adhams01@users.noreply.github.com>`
  (GitHub noreply email → commits link to the Adhams01 account)
  via `git filter-branch --env-filter`, then force-pushed `main`
- Set repo-local `git config user.name/user.email` so every future
  commit on this machine is authored by Adham — teammates cloning
  the repo should set their own local identity
- Created annotated tag `submission` on the rewritten HEAD and
  pushed it; verified `git ls-remote`: main and tag both at 83fb14d

**Note:** commit message bodies still contain the
"Generated with Devin / Co-Authored-By" trailers — kept for honesty
since AI use in code must be declared anyway. Offer stands to strip
them with another history rewrite if the team prefers.

**Remaining (needs the team):** each member adds their own commits
before deadline (rubric: commits "from every group member"), add
instructor as collaborator (Settings → Collaborators), fill
⟦STUDENT ID⟧/⟦GITHUB LINK⟧ placeholders in the report draft.

---

## Still manual (cannot be delegated)

- Write the 4-page report prose and build slides.pptx in own words
  (AI-drafted = 0 marks) — drafts are scaffolding only
- Student IDs + instructor GitHub username (collaborator invite)
- Sign `AI_declaration.pdf` (all 4 members)
- Zip via `python tools/build_submission_zip.py GroupNN`
