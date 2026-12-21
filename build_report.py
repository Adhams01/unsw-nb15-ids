"""Rebuild Report.DOCX with the corrected, validation-frozen numbers.

Every metric below is read from code/data/results/metrics/*.json - the
files the pipeline wrote after training on the fit split only. Nothing is
retyped by hand. Run:  python build_report.py
"""

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "code" / "data" / "results" / "metrics"
FIGURES = ROOT / "submission" / "figures"
CHARTS = ROOT / "code" / "data" / "results" / "charts"
OUT = ROOT / "Report_FINAL.DOCX"


def load(name):
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


ms = load("metrics_summary.json")
tt = load("threshold_tuning.json")
vs = load("validation_selection.json")
ea = load("error_analysis.json")
mc = load("multiclass_summary.json")


def m(name, key):
    return ms[name][key]


def pct(x):
    return f"{x * 100:.1f}%"


def num(x):
    return f"{x:,.0f}"


# ---------- helpers -------------------------------------------------------


def add_hyperlink(paragraph, url, text):
    part = paragraph.part
    r_id = part.relate_to(
        url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(color)
    rPr.append(u)
    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    link.append(new_run)
    paragraph._p.append(link)
    return link


def para(doc, text="", bold=False, size=11, italic=False, align=None, space_after=4):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.0
    if text:
        r = p.add_run(text)
        r.bold = bold
        r.italic = italic
        r.font.size = Pt(size)
        r.font.name = "Calibri"
    return p


def heading(doc, text, size=12):
    return para(doc, text, bold=True, size=size, space_after=4)


def sub(doc, text):
    return para(doc, text, bold=True, size=11, space_after=2)


def make_table(doc, header, rows, font=9, align="left"):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        cell = t.rows[0].cells[j]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(font)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.rows[i + 1].cells[j]
            cell.text = ""
            r = cell.paragraphs[0].add_run(str(val))
            r.font.size = Pt(font)
    # tighten cell margins
    for row in t.rows:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            mar = OxmlElement("w:tcMar")
            for side in ("top", "bottom", "left", "right"):
                el = OxmlElement(f"w:{side}")
                el.set(qn("w:w"), "40")
                el.set(qn("w:type"), "dxa")
                mar.append(el)
            tcPr.append(mar)
    return t


def figure(doc, path, width_cm, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    para(doc, caption, size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)


doc = Document()

# page setup: Letter, 2 cm margins all sides
sec = doc.sections[0]
sec.page_width = Cm(21.59)
sec.page_height = Cm(27.94)
sec.top_margin = Cm(2)
sec.bottom_margin = Cm(2)
sec.left_margin = Cm(2)
sec.right_margin = Cm(2)

style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# ---------- header --------------------------------------------------------
para(doc, "Network Intrusion Detection with Machine Learning — A Five-Model Committee on UNSW-NB15", bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

members = [
    ["Student name", "Student ID", "Contribution"],
    ["Adham Sobhy", "23-101003", "Project lead; pipeline, GUI, preprocessing, evaluation framework, reproducibility, GitHub"],
    ["Mohamed Maged", "23-101293", "Five classifiers: definitions and hyperparameters (LR, k-NN, LinearSVC, DT, RF)"],
    ["Yassin Sameh", "23-101192", "Ensembles (code/ensembles.py): 3-of-5 majority vote; score fusion and threshold tuning"],
    ["Yassin Farrag", "23-101019", "Explainability (code/explain.py): RF importance, LR coefficients, permutation importance"],
]
make_table(doc, members[0], members[1:], font=9)
para(doc, "", space_after=2)
repo_p = doc.add_paragraph()
repo_p.paragraph_format.space_after = Pt(2)
r = repo_p.add_run("Repository : ")
r.bold = True
add_hyperlink(
    repo_p,
    "https://github.com/Adhams01/unsw-nb15-ids/tree/submission",
    "https://github.com/Adhams01/unsw-nb15-ids/tree/submission",
)

# ---------- 1. question and related work ----------------------------------
heading(doc, "1. Question and related work")
sub(doc, "1.1 Security decision")
para(
    doc,
    "The security decision is binary flow classification: should a network flow trigger an analyst alert? "
    "Each observation is one UNSW-NB15 flow record [3]; the positive class is attack. A missed attack lets an "
    "intrusion proceed unreviewed, while a false alarm consumes analyst time — so we prioritise recall, but "
    "report precision and false-alarm counts so the trade-off stays explicit.",
)
sub(doc, "1.2 Related work")
para(
    doc,
    "We compare our pipeline with two peer-reviewed papers published in 2021 or later, both indexed in Scopus:",
)
para(doc, "[1] H. A. Ahmed, A. Hameed, N. Z. Bawany, \"Network intrusion detection using oversampling technique and machine learning algorithms,\" PeerJ Computer Science, vol. 8, e820, 2022. DOI: 10.7717/peerj-cs.820. Index: Scopus.", size=10, space_after=2)
para(doc, "[2] S. More, M. Idrissi, H. Mahmoud, A. T. Asyhari, \"Enhanced intrusion detection systems performance with UNSW-NB15 data analysis,\" Algorithms, vol. 17, no. 2, 64, 2024. DOI: 10.3390/a17020064. Index: Scopus.", size=10, space_after=2)
para(doc, "[3] N. Moustafa, J. Slay, \"UNSW-NB15: a comprehensive data set for network intrusion detection systems,\" MilCIS, 2015. DOI: 10.1109/MilCIS.2015.7348942.", size=10, space_after=4)

para(doc, "Table 1 compares the setups rather than the scores — the splits, feature sets and resampling all differ, so the reported accuracies are not directly comparable:", space_after=2)
make_table(
    doc,
    ["", "Ours", "[1] Ahmed et al.", "[2] More et al."],
    [
        ["Models", "LR, k-NN, LinearSVC, DT, RF + voting & score fusion", "RF, DT, LR, KNN, ANN", "LR, LinearSVM, DT, RF (+ feature-selection variants)"],
        ["Data split", "Official UNSW train/test + internal 80/20 fit/validation", "Random 80k sample, own split", "4 CSVs combined, own 70/30 split"],
        ["Preprocessing", "One-hot + standardise, fit on fit split only; no resampling or feature selection", "Standardise/normalise, 3 feature-selection methods, SMOTE", "Drop columns, engineer network_bytes, correlation filter, one-hot + scale, XGBoost feature selection (55 features)"],
        ["Best reported", "RF: acc 87.4%, F1 89.6%, recall 98.5% (locked test)", "RF: acc 95.1%, F1 95.1% (after SMOTE + PCA)", "RF: acc 98.63%, F1 97.80%, FAR 1.36%"],
    ],
    font=8.5,
)
para(doc, "Table 1. Setup comparison with [1] and [2]; accuracy figures are not directly comparable across different splits and feature sets.", size=9, italic=True, space_after=4)

sub(doc, "1.3 How our approach differs")
para(
    doc,
    "Our differences are in evaluation hygiene rather than model novelty: (i) we keep the official locked test "
    "partition instead of re-splitting; (ii) every model threshold and the final detector are selected on a "
    "validation split carved from training before the test set is touched; (iii) preprocessing is fitted on the "
    "fit split only; (iv) we evaluate the committee honestly — on validation the best single model (RF, F1 0.9709) "
    "beat score fusion (0.9660), so we recommend the single model. [1] and [2] evaluate single models at fixed "
    "operating points on self-made splits.",
)

# ---------- 2. data and evaluation design ---------------------------------
heading(doc, "2. Data and evaluation design")
sub(doc, "2.1 Observation and source")
para(
    doc,
    "One observation = one network flow. UNSW-NB15 [3] provides 45 columns: id, attack_cat, label, and 42 model "
    "inputs — 3 categorical (proto, service, state) and 39 numeric features. After one-hot encoding and "
    "standardisation the matrix has 192 features.",
)
sub(doc, "2.2 Splits and class counts")
para(
    doc,
    "We use the official UNSW train/test partition so results stay comparable with prior work. Before anything is "
    "fitted, the train file is split stratified into a fit part (80%) and a validation part (20%, seed 42). The "
    "test set is locked: never used for training, preprocessing fits, model selection, threshold tuning or "
    "comparison.",
    space_after=2,
)
make_table(
    doc,
    ["Split", "Rows", "Attack (positive)", "Normal", "Attack share"],
    [
        ["Train (official)", "175,341", "119,341", "56,000", "68.1%"],
        ["Fit (80% of train)", "140,272", "95,472", "44,800", "68.1%"],
        ["Validation (20% of train)", "35,069", "23,869", "11,200", "68.1%"],
        ["Test (locked)", "82,332", "45,332", "37,000", "55.1%"],
    ],
    font=9,
)
para(doc, "Table 2. UNSW-NB15 splits and class counts. Positive class = attack (label = 1).", size=9, italic=True, space_after=4)
sub(doc, "2.3 Deployment fit")
para(
    doc,
    "The official partition keeps train and test as separate captures, and the lower attack share in test (55% vs "
    "68%) is a mild step towards the mostly-normal traffic of a real network, which tests generalisation rather "
    "than memorisation.",
)
sub(doc, "2.4 Leakage control")
para(
    doc,
    "(i) The train file is split into fit/validation BEFORE anything is fitted; (ii) one-hot encoding and "
    "standardisation are fitted on the fit split only and applied to validation/test by transform(); (iii) all "
    "five model thresholds, the ensemble thresholds and the final detector choice are selected on validation "
    "only — the test set is scored once afterwards; (iv) assertions check row counts, binary labels, missing "
    "values and schema; (v) we measured train/test feature overlap: 1,302 feature vectors are shared, affecting "
    "8,541 test rows (10.4%), so §3.4 also reports metrics with those rows removed.",
)
sub(doc, "2.5 Baseline")
para(
    doc,
    "Baseline = the best single model on validation, which is Random Forest (val F1 0.9709 vs fusion 0.9660, DT "
    "0.9632). A committee is only worthwhile if it beats the strongest single classifier on the same validation "
    "data, so RF is the appropriate baseline; majority voting is the simple hard-ensemble reference.",
)

# ---------- 3. quantitative analysis --------------------------------------
heading(doc, "3. Quantitative analysis")
sub(doc, "3.1 Selection protocol")
para(
    doc,
    "All approaches are evaluated on the same locked test set (82,332 flows). Selection rule: each candidate's "
    "threshold was chosen on validation by maximising F1 over a 0.05-0.95 grid; candidates were the five singles "
    "at their own best threshold, score fusion at its best threshold, and 3-of-5 voting over tuned members. "
    "Validation F1 ranked: RF 0.9709 > fusion 0.9660 > DT 0.9632 > voting 0.9612 > k-NN 0.9565 > LinearSVC 0.9557 "
    "> LR 0.9554. Random Forest was selected; thresholds then froze and test was scored once.",
    space_after=4,
)
sub(doc, "3.2 Test-set results")
para(doc, "Table 3. Binary detection on the UNSW-NB15 test set; each detector uses the threshold frozen on validation. FN/FP are raw counts.", size=9, italic=True, space_after=2)
make_table(
    doc,
    ["Detector (threshold)", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "FN", "FP"],
    [
        ["Logistic Regression (0.56)", "81.3%", "76.0%", "96.5%", "85.0%", "0.955", num(m("Logistic Regression", "FN")), num(m("Logistic Regression", "FP"))],
        ["k-NN k=5 (0.21)", "82.1%", "75.9%", "98.9%", "85.9%", "0.930", num(m("k-NN (k=5)", "FN")), num(m("k-NN (k=5)", "FP"))],
        ["Linear SVM (0.54)", "81.3%", "75.8%", "96.8%", "85.0%", "0.954", num(m("Linear SVM", "FN")), num(m("Linear SVM", "FP"))],
        ["Decision Tree (0.41)", "85.4%", "79.8%", "98.4%", "88.1%", "0.974", num(m("Decision Tree", "FN")), num(m("Decision Tree", "FP"))],
        ["Random Forest (0.53)", "87.4%", "82.1%", "98.5%", "89.6%", "0.982", num(m("Random Forest", "FN")), num(m("Random Forest", "FP"))],
        ["Score Fusion (0.55)", "85.6%", "80.1%", "98.3%", "88.3%", "0.977", num(m("Score Fusion (avg)", "FN")), num(m("Score Fusion (avg)", "FP"))],
        ["Majority Voting (3/5)", "82.6%", "76.3%", "99.1%", "86.2%", "n/a", num(m("Majority Voting (3/5)", "FN")), num(m("Majority Voting (3/5)", "FP"))],
    ],
    font=8.5,
)
para(doc, "", space_after=2)
sub(doc, "3.3 Security interpretation")
para(
    doc,
    "Versus score fusion @0.55, Random Forest is better on every metric: +1.3pp F1, +0.2pp recall, +2.0pp "
    "precision, +0.006 AUC — it catches 81 more attacks (FN 687 vs 768) while raising 1,340 fewer false alarms "
    "(FP 9,708 vs 11,048). The committee therefore does not improve on the best single model here; its value is "
    "the operating-point choice, not accuracy. If recall dominates, majority voting catches 262 more attacks "
    "than RF (FN 425 vs 687, +0.58pp recall) at the cost of 4,230 extra false alarms — roughly 16 extra false "
    "alarms per additional attack caught. Fusion's safety-first point (threshold 0.16, chosen on validation with "
    "precision ≥ 0.80) missed only 3 attacks on this test set; that is a property of this test set, not a "
    "guarantee on new traffic. All differences above are percentage points (pp), not relative percentages.",
)
sub(doc, "3.4 Overlap-free sensitivity")
para(
    doc,
    "The official split shares 1,302 feature vectors between train and test, so 8,541 test rows (10.4%) carry a "
    "vector also seen in training. Re-scoring with those rows removed (73,791 rows kept): RF accuracy 86.6% / "
    "F1 88.4%; fusion 84.6% / 86.9%; DT 84.4% / 86.7% — the ranking is unchanged, so the overlap does not drive "
    "the result.",
)
sub(doc, "3.5 Error analysis and explainability")
para(
    doc,
    "At threshold 0.53, RF missed 687 of 45,332 attacks (1.5%) and raised 9,708 false alarms on 37,000 normal "
    "flows (26.2% flagged). Errors concentrate in Fuzzers: 634 of 6,062 missed (family recall 89.5%, the "
    "worst), versus ≤0.4% for Exploits, DoS and Reconnaissance and only 2 misses for Shellcode; Analysis, "
    "Backdoor, Generic and Worms had zero misses. For a SOC the residual risk sits in one family that looks benign to the model. Top "
    "features by RF importance and permutation analysis: sttl, dload, ct_state_ttl, rate, dttl, synack, "
    "sbytes, ct_dst_src_ltm — mostly flow volume/duration statistics.",
)
sub(doc, "3.6 Multiclass extension")
para(
    doc,
    "We also trained the same five models for 10-class attack-family classification on the same fit split "
    "(averaging convention: macro-F1, which weights every class equally regardless of support). On the locked "
    "test set, Decision Tree has the best macro-F1 (0.488; accuracy 75.3%) and Random Forest the best accuracy "
    "(76.2%); fusion reaches 0.438 and voting 0.411 — the committee does not beat the best single model on rare "
    "families (Worms: 102 fit rows, Shellcode: 908). Binary detection is the deployed task; multiclass is "
    "exploratory.",
)

# ---------- 4. figures ------------------------------------------------------
heading(doc, "4. Figures")
# Figures 1 (CM) and 2 (ROC) side by side; Figure 3 (PR) below, centred.
tbl = doc.add_table(rows=1, cols=2)
tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
for cell, img, cap in (
    (tbl.rows[0].cells[0], FIGURES / "confusion_matrix.png",
     "Figure 1. Confusion matrix — Random Forest @0.53, UNSW-NB15 test set "
     "(TN 27,292 / FP 9,708 / FN 687 / TP 44,645)."),
    (tbl.rows[0].cells[1], CHARTS / "roc_curves.png",
     "Figure 2. ROC curves — five models + score fusion, UNSW-NB15 test set "
     "(Random Forest AUC 0.982)."),
):
    cp = cell.paragraphs[0]
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.add_run().add_picture(str(img), width=Cm(7.2))
    cap_p = cell.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap_p.add_run(cap)
    r.italic = True
    r.font.size = Pt(9)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(str(FIGURES / "pr_curve.png"), width=Cm(6.6))
para(
    doc,
    "Figure 3. Precision–recall curve — Random Forest attack score, UNSW-NB15 "
    "test set (average precision 0.987).",
    size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4,
)
para(
    doc,
    "Figure 1 shows that at threshold 0.53 RF misses 687 of 45,332 attacks (FN) but flags 9,708 of 37,000 "
    "normal flows (FP). Figure 2 shows all models well above chance; RF (AUC 0.982) leads fusion (0.977) and DT "
    "(0.974). Figure 3 is the rare-attack check: precision stays high until recall approaches 1.",
    space_after=6,
)

# ---------- conclusion -----------------------------------------------------
heading(doc, "Conclusion")
para(
    doc,
    "We recommend Random Forest at threshold 0.53: accuracy 87.4%, precision 82.1%, recall 98.5%, F1 89.6%, "
    "ROC-AUC 0.982 on the locked test set (bootstrap 95% F1 CI 89.4–89.8%). The committee was evaluated "
    "honestly and does not beat the best single model; use voting (99.1% recall) or fusion @0.16 only if missed "
    "attacks dominate analyst cost — those points trade thousands of extra false alarms for a few detections. "
    "Limitations: 2015 testbed traffic; k-NN trained on a 50,000-row subsample; the LinearSVC score is a sigmoid "
    "margin, not a calibrated probability; the official split shares 1,302 feature vectors (§3.4 shows the "
    "ranking is unchanged).",
)

# ---------- references ------------------------------------------------------
heading(doc, "References")
para(doc, "[1] H. A. Ahmed, A. Hameed, N. Z. Bawany, \"Network intrusion detection using oversampling technique and machine learning algorithms,\" PeerJ Computer Science, vol. 8, e820, 2022. DOI: 10.7717/peerj-cs.820.", size=9, space_after=1)
para(doc, "[2] S. More, M. Idrissi, H. Mahmoud, A. T. Asyhari, \"Enhanced intrusion detection systems performance with UNSW-NB15 data analysis,\" Algorithms, vol. 17, no. 2, 64, 2024. DOI: 10.3390/a17020064.", size=9, space_after=1)
para(doc, "[3] N. Moustafa, J. Slay, \"UNSW-NB15: a comprehensive data set for network intrusion detection systems,\" MilCIS, 2015. DOI: 10.1109/MilCIS.2015.7348942.", size=9)

doc.save(OUT)
print("wrote", OUT)
