"""IDS console - a security-operations style app for the UNSW-NB15 detector.

Run:  python src/gui.py        (or double-click launch_gui.bat)

Pages:
  Dashboard       headline KPIs + the report's key charts, read from results/
  Analyze Flow    pick a real test flow and watch the 5-model committee vote,
                  with the fused score against the tuned threshold - the
                  detector itself, running in-process from results/models/
  Performance     every model's binary metrics + multiclass family results
  Error Analysis  where the missed attacks and false alarms sit, and what
                  they mean for a security analyst
  Run Pipeline    launch pipeline stages and watch the console
  About           project, team, reproduce command, documents

Only stdlib tkinter, pandas and the project's own modules are used, so every
line can be explained at the viva.
"""

import json
import random
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import committee
import demo
from config import (
    CAT_COLS,
    CHARTS_DIR,
    DROP_COLS,
    METRICS_DIR,
    RESULTS,
    ROOT,
    TEST_CSV,
)

FIGURES_DIR = RESULTS / "figures"

# ---------------------------------------------------------------- theme ----
BG, PANEL, EDGE = "#0d1420", "#131c2b", "#22304a"
TEXT, MUTED, ACCENT = "#e8eef7", "#8fa3bf", "#3fb1e8"
GREEN, RED = "#46c78c", "#e35d6a"
ATTACK_BG, NORMAL_BG = "#4a1d24", "#14382a"
FONT = "Segoe UI"

PAGES = [
    "Dashboard",
    "Analyze Flow",
    "Performance",
    "Error Analysis",
    "Run Pipeline",
    "About",
]

PAGE_SUBS = {
    "Dashboard": "Headline results measured on the held-out test set",
    "Analyze Flow": "Run the trained committee on real UNSW-NB15 test flows",
    "Performance": "Binary metrics for all 7 approaches + attack families",
    "Error Analysis": "Missed attacks and false alarms, by family and votes",
    "Run Pipeline": "Start pipeline stages and watch the console",
    "About": "Project, team, reproducibility and documents",
}

# Raw flow fields shown on the Analyze page (all exist in the test CSV).
FLOW_FIELDS = [
    "dur",
    "proto",
    "service",
    "state",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sinpkt",
    "dinpkt",
    "tcprtt",
    "synack",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_srv_dst",
]

DOC_FILES = [
    (
        "Technical report (full version)",
        ROOT / "docs" / "UNSW_NB15_Technical_Report_Team_Masters.docx",
    ),
    ("Workload plan", ROOT / "docs" / "Team_Masters_Workload_Plan.docx"),
    (
        "Report draft (submission, 4 pages)",
        ROOT / "submission" / "report_draft.docx",
    ),
    ("Slides draft (submission)", ROOT / "submission" / "slides_draft.docx"),
    (
        "AI declaration template",
        ROOT / "submission" / "AI_declaration_template.docx",
    ),
    (
        "Final results deck",
        ROOT / "presentation" / "UNSW_NB15_Final_Results_Team_Masters.pptx",
    ),
]

RUN_COMMANDS = [
    (
        "Full experiment (5 models + fusion + multiclass)",
        [sys.executable, str(Path(__file__).parent / "pipeline.py")],
    ),
    (
        "Error analysis (family + vote bands)",
        [sys.executable, str(Path(__file__).parent / "errors.py")],
    ),
    (
        "Report figures (confusion matrix + PR curve)",
        [sys.executable, str(Path(__file__).parent / "make_report_figures.py")],
    ),
]


def load_json(path, default=None):
    """Read a JSON file, returning default when it does not exist yet."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default if default is not None else {}


class Detector:
    """Lazy loader for the saved committee and the test set.

    Loading 30 MB of models plus an 82k-row CSV takes a few seconds, so it
    runs on a background thread; the UI polls `state` via on_done callbacks.
    """

    def __init__(self):
        """Start in the idle state with nothing loaded."""
        self.state = "idle"  # idle | loading | ready | error
        self.error = None
        self.test = None
        self.num_cols = None
        self.pre = None
        self.models = None
        self.threshold = 0.5

    def load_async(self, on_done):
        """Load committee + test CSV in a thread; call on_done() when finished."""
        if self.state in ("loading", "ready"):
            on_done()
            return
        self.state = "loading"

        def worker():
            """Do the slow I/O off the UI thread, then report the outcome."""
            try:
                test = pd.read_csv(TEST_CSV)
                num_cols = [c for c in test.columns if c not in DROP_COLS + CAT_COLS]
                pre, models, threshold = committee.load_committee()
                self.test, self.num_cols = test, num_cols
                self.pre, self.models, self.threshold = pre, models, threshold
                self.state = "ready"
            except Exception as exc:  # noqa: BLE001 - any load failure
                # (missing CSV, missing models, corrupt joblib) must reach
                # the UI as a readable message, not crash the app.
                self.error = exc
                self.state = "error"
            on_done()

        threading.Thread(target=worker, daemon=True).start()

    def pick_index(self, kind, rng):
        """Return a positional index into the test frame.

        kind is 'attack', 'normal' or 'any'; rng is a random.Random so the
        choice stays reproducible per session.
        """
        if kind == "attack":
            pool = self.test.index[self.test["label"] == 1]
        elif kind == "normal":
            pool = self.test.index[self.test["label"] == 0]
        else:
            pool = self.test.index
        return int(rng.choice(list(pool)))

    def classify(self, pos):
        """Score one test row through the whole committee.

        Returns the dict built by demo.classify_rows: per-model votes and
        scores, fused score, majority and fusion decisions, ground truth.
        """
        row = self.test.iloc[pos : pos + 1]
        return demo.classify_rows(
            self.pre, self.models, self.threshold, row, self.num_cols
        )[0]


class App(tk.Tk):
    """Main window: sidebar navigation + one content page at a time."""

    def __init__(self):
        """Build the window shell, theme, detector handle and first page."""
        super().__init__()
        self.title("UNSW-NB15 IDS Console - Team Masters")
        self.geometry("1240x800")
        self.minsize(1020, 680)
        self.configure(bg=BG)
        self.detector = Detector()
        self.rng = random.Random(42)
        self._imgs = []  # keep PhotoImage references alive
        self._style()
        self._build_chrome()
        self.show_page("Dashboard")

    # ---------------------------------------------------------- chrome ----
    def _style(self):
        """Flat dark ttk theme so every widget matches the palette."""
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=(FONT, 10))
        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG, foreground=TEXT)
        s.configure(
            "Treeview",
            background=PANEL,
            fieldbackground=PANEL,
            foreground=TEXT,
            rowheight=24,
        )
        s.configure("Treeview.Heading", background=EDGE, foreground=TEXT)
        s.configure("TButton", background=PANEL, foreground=TEXT, padding=6)
        s.map("TButton", background=[("active", EDGE)])

    def _build_chrome(self):
        """Left sidebar + header + page holder."""
        side = tk.Frame(
            self,
            bg=PANEL,
            width=210,
            highlightbackground=EDGE,
            highlightthickness=1,
        )
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(
            side,
            text="IDS CONSOLE",
            bg=PANEL,
            fg=TEXT,
            font=(FONT, 15, "bold"),
        ).pack(anchor="w", padx=18, pady=(20, 0))
        tk.Label(
            side,
            text="UNSW-NB15 · Team Masters",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(anchor="w", padx=18)
        self.nav = {}
        for name in PAGES:
            b = tk.Label(
                side,
                text=name,
                bg=PANEL,
                fg=TEXT,
                font=(FONT, 11),
                anchor="w",
                padx=18,
                pady=12,
                cursor="hand2",
            )
            b.pack(fill="x")
            b.bind("<Button-1>", lambda _e, n=name: self.show_page(n))
            self.nav[name] = b
        tk.Label(
            side,
            text="seed 42 · official split",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(side="bottom", anchor="w", padx=18, pady=14)

        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        head = tk.Frame(main, bg=BG)
        head.pack(fill="x", padx=28, pady=(20, 4))
        self.h_title = tk.Label(head, text="", bg=BG, fg=TEXT, font=(FONT, 18, "bold"))
        self.h_title.pack(anchor="w")
        self.h_sub = tk.Label(head, text="", bg=BG, fg=MUTED, font=(FONT, 10))
        self.h_sub.pack(anchor="w", pady=(2, 0))
        tk.Frame(main, bg=EDGE, height=1).pack(fill="x", padx=28, pady=(10, 14))
        self.page = tk.Frame(main, bg=BG)
        self.page.pack(fill="both", expand=True, padx=28, pady=(0, 20))

    def show_page(self, name):
        """Swap the visible page and highlight the sidebar entry."""
        for child in self.page.winfo_children():
            child.destroy()
        for n, b in self.nav.items():
            b.configure(
                bg="#1a2740" if n == name else PANEL,
                fg=ACCENT if n == name else TEXT,
            )
        self.h_title.configure(text=name)
        self.h_sub.configure(text=PAGE_SUBS[name])
        getattr(self, f"page_{name.lower().replace(' ', '_')}")()

    # -------------------------------------------------------- widgets -----
    def card(self, parent, title, subtitle=None):
        """A bordered panel with an optional heading; returns (box, body)."""
        box = tk.Frame(parent, bg=PANEL, highlightbackground=EDGE, highlightthickness=1)
        tk.Label(box, text=title, bg=PANEL, fg=TEXT, font=(FONT, 11, "bold")).pack(
            anchor="w", padx=14, pady=(12, 2)
        )
        if subtitle:
            tk.Label(box, text=subtitle, bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(
                anchor="w", padx=14
            )
        body = tk.Frame(box, bg=PANEL)
        body.pack(fill="both", expand=True, padx=14, pady=(8, 14))
        return box, body

    def kpi(self, parent, label, value, sub=""):
        """One headline number tile."""
        box = tk.Frame(parent, bg=PANEL, highlightbackground=EDGE, highlightthickness=1)
        tk.Label(box, text=label.upper(), bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(
            anchor="w", padx=12, pady=(10, 0)
        )
        tk.Label(box, text=value, bg=PANEL, fg=ACCENT, font=(FONT, 20, "bold")).pack(
            anchor="w", padx=12
        )
        if sub:
            tk.Label(box, text=sub, bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(
                anchor="w", padx=12, pady=(0, 10)
            )
        else:
            tk.Label(box, text=" ", bg=PANEL, font=(FONT, 8)).pack()
        return box

    def photo(self, path, max_w=520, max_h=340):
        """Load a PNG as a PhotoImage, downscaled to fit; None if missing."""
        try:
            from PIL import Image, ImageTk
        except ImportError:
            return None
        p = Path(path)
        if not p.exists():
            return None
        im = Image.open(p)
        im.thumbnail((max_w, max_h))
        photo = ImageTk.PhotoImage(im)
        self._imgs.append(photo)  # keep a reference or Tk drops it
        return photo

    def chart_label(self, parent, path, caption, max_w=520, max_h=340):
        """Show one chart image with a caption, or a 'missing' note."""
        photo = self.photo(path, max_w, max_h)
        if photo is None:
            tk.Label(
                parent,
                text=f"{caption}\n(chart not generated yet)",
                bg=PANEL,
                fg=MUTED,
                font=(FONT, 9),
                justify="left",
            ).pack(anchor="w", pady=6)
            return
        tk.Label(parent, image=photo, bg=PANEL).pack(anchor="w", pady=(4, 0))
        tk.Label(parent, text=caption, bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(
            anchor="w"
        )

    def open_path(self, path):
        """Open a file/folder with the OS default handler."""
        p = Path(path)
        if p.is_dir():
            subprocess.Popen(["explorer", str(p)])
        elif p.exists():
            subprocess.Popen(["cmd", "/c", "start", "", str(p)])
        else:
            self.h_sub.configure(text=f"not found: {p.name}")

    def status(self, text):
        """Flash a short message in the header subtitle."""
        self.h_sub.configure(text=text)
        self.after(4000, lambda: self.show_page(self.h_title.cget("text")))

    # -------------------------------------------------------- pages ------
    def page_dashboard(self):
        """KPI tiles + the three figures the report relies on."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)

        metrics = load_json(METRICS_DIR / "metrics_summary.json", {})
        tuning = load_json(METRICS_DIR / "threshold_tuning.json", {})
        meta = load_json(METRICS_DIR / "run_metadata.json", {})
        thr = tuning.get("recommended_threshold", 0.55)
        op = tuning.get("test_operating_points", {}).get(f"tuned_f1_{thr:.2f}", {})
        fus = metrics.get("Score Fusion (avg)", {})
        maj = metrics.get("Majority Voting (3/5)", {})

        kpis = tk.Frame(wrap, bg=BG)
        kpis.pack(fill="x", pady=(0, 10))
        for i, (lab, val, sub) in enumerate(
            [
                (
                    "Score fusion F1",
                    f"{op.get('f1', fus.get('f1', 0)) * 100:.1f}%",
                    "tuned threshold",
                ),
                (
                    "Attack recall",
                    f"{op.get('recall', fus.get('recall', 0)) * 100:.1f}%",
                    f"{op.get('FN', '?'):,} attacks missed",
                ),
                (
                    "ROC-AUC",
                    f"{op.get('roc_auc', fus.get('roc_auc', 0)):.3f}",
                    "continuous score",
                ),
                (
                    "Voting recall",
                    f"{maj.get('recall', 0) * 100:.1f}%",
                    "3 of 5 models vote attack",
                ),
            ]
        ):
            self.kpi(kpis, lab, val, sub).grid(
                row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0)
            )
            kpis.columnconfigure(i, weight=1)

        cols = tk.Frame(wrap, bg=BG)
        cols.pack(fill="both", expand=True)
        for i, (fname, cap) in enumerate(
            [
                (
                    CHARTS_DIR / "roc_curves.png",
                    (
                        "ROC curves - score fusion (AUC 0.977) vs best single "
                        "model Random Forest (0.982), test set"
                    ),
                ),
                (
                    CHARTS_DIR / "confusion_matrices.png",
                    "Confusion matrices with counts - fusion @ threshold 0.55",
                ),
                (
                    FIGURES_DIR / "class_distribution.png",
                    "UNSW-NB15 label distribution - train 175,341 / test 82,332",
                ),
            ]
        ):
            box, body = self.card(cols, cap.split(" - ")[0])
            box.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            cols.columnconfigure(i, weight=1)
            self.chart_label(body, fname, cap, max_w=380, max_h=300)

        tk.Label(
            wrap,
            text=f"Run metadata: {meta.get('encoded_feature_count', '?')} "
            f"encoded features - generated {meta.get('generated_at', 'n/a')}",
            bg=BG,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(anchor="w", pady=(8, 0))

    # ------------------------------------------------- analyze flow ------
    def page_analyze_flow(self):
        """The detector itself: pick a flow, watch the committee vote."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        wrap.columnconfigure(0, weight=1)
        wrap.columnconfigure(1, weight=1)

        # ---- left: flow selection + raw features ----
        left = tk.Frame(wrap, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        box, body = self.card(left, "1 · Load the detector")
        box.pack(fill="x", pady=(0, 10))
        self.det_status = tk.Label(
            body,
            text="Committee not loaded yet.",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
            wraplength=460,
            justify="left",
        )
        self.det_status.pack(anchor="w")
        tk.Button(
            body,
            text="Load committee + test set",
            command=self._load_detector,
            bg=ACCENT,
            fg="#FFFFFF",
            relief="flat",
            font=(FONT, 10, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(anchor="w", pady=(8, 0))

        box2, body2 = self.card(left, "2 · Pick a test flow")
        box2.pack(fill="x", pady=(0, 10))
        btns = tk.Frame(body2, bg=PANEL)
        btns.pack(fill="x")
        for label, kind in [
            ("Random attack", "attack"),
            ("Random normal", "normal"),
            ("Surprise me", "any"),
        ]:
            tk.Button(
                btns,
                text=label,
                command=lambda k=kind: self._pick(k),
                bg=PANEL,
                fg=TEXT,
                relief="flat",
                font=(FONT, 9),
                padx=10,
                pady=4,
                cursor="hand2",
            ).pack(side="left", padx=(0, 6))
        row = tk.Frame(body2, bg=PANEL)
        row.pack(fill="x", pady=(8, 0))
        tk.Label(row, text="row #", bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(
            side="left"
        )
        self.row_var = tk.StringVar(value="")
        ent = tk.Entry(
            row,
            textvariable=self.row_var,
            width=8,
            bg="#0a0f18",
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
        )
        ent.pack(side="left", padx=6)
        tk.Button(
            row,
            text="Go",
            command=self._pick_index,
            bg=PANEL,
            fg=ACCENT,
            relief="flat",
            font=(FONT, 9),
            padx=10,
            cursor="hand2",
        ).pack(side="left")

        box3, body3 = self.card(left, "Flow features", "raw CSV fields")
        box3.pack(fill="both", expand=True)
        self.flow_grid = tk.Frame(body3, bg=PANEL)
        self.flow_grid.pack(fill="both", expand=True)
        self._flow_empty = tk.Label(
            self.flow_grid,
            text="Pick a flow to inspect its features.",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
        )
        self._flow_empty.pack(anchor="w", pady=8)

        # ---- right: committee verdict ----
        right = tk.Frame(wrap, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        box4, body4 = self.card(right, "3 · Committee verdict")
        box4.pack(fill="x", pady=(0, 10))
        self.verdict = tk.Label(
            body4,
            text="-",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 22, "bold"),
            pady=10,
        )
        self.verdict.pack(fill="x")
        self.vote_line = tk.Label(
            body4,
            text="",
            bg=PANEL,
            fg=TEXT,
            font=(FONT, 10),
            pady=4,
        )
        self.vote_line.pack(fill="x")

        self.tiles = tk.Frame(body4, bg=PANEL)
        self.tiles.pack(fill="x", pady=6)
        self.tile_labels = []
        for _ in range(5):
            t = tk.Label(
                self.tiles,
                text="-",
                bg="#1a2233",
                fg=MUTED,
                font=(FONT, 9, "bold"),
                width=22,
                pady=26,
            )
            t.pack(side="left", padx=(0, 6), fill="x", expand=True)
            self.tile_labels.append(t)

        self.gauge = tk.Canvas(body4, bg=PANEL, height=34, highlightthickness=0)
        self.gauge.pack(fill="x", pady=(4, 0))
        self.gauge_text = tk.Label(
            body4,
            text="",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
            pady=4,
        )
        self.gauge_text.pack(fill="x")

        box5, body5 = self.card(right, "Ground truth", "analyst validation")
        box5.pack(fill="x")
        self.truth_btn = tk.Button(
            body5,
            text="Reveal ground truth",
            command=self._reveal_truth,
            bg=PANEL,
            fg=ACCENT,
            relief="flat",
            font=(FONT, 10),
            padx=12,
            pady=5,
            cursor="hand2",
            state="disabled",
        )
        self.truth_btn.pack(anchor="w")
        self.truth_label = tk.Label(
            body5,
            text="Decide first, then check - like a real SOC queue.",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
            wraplength=480,
            justify="left",
        )
        self.truth_label.pack(anchor="w", pady=(8, 0))

    def _load_detector(self):
        """Start loading the committee in the background."""
        self.det_status.configure(
            text="Loading committee + test set - a few seconds ...",
            fg=ACCENT,
        )

        def done():
            """Refresh the panel once loading finishes (UI thread)."""
            if self.detector.state == "ready":
                n = len(self.detector.test)
                self.det_status.configure(
                    text=f"Ready - {n:,} test flows loaded, "
                    f"{len(self.detector.models)} models, "
                    f"threshold {self.detector.threshold:.2f}.",
                    fg=GREEN,
                )
            else:
                self.det_status.configure(
                    text=f"Load failed: {self.detector.error}",
                    fg=RED,
                )

        self.detector.load_async(lambda: self.after(0, done))

    def _pick(self, kind):
        """Pick a random flow of the requested class and classify it."""
        if self.detector.state != "ready":
            self.status("Load the detector first")
            return
        pos = self.detector.pick_index(kind, self.rng)
        self._classify(pos)

    def _pick_index(self):
        """Classify the flow at the row number typed by the user."""
        if self.detector.state != "ready":
            self.status("Load the detector first")
            return
        try:
            pos = int(self.row_var.get())
        except ValueError:
            self.status("row # must be an integer")
            return
        if not 0 <= pos < len(self.detector.test):
            self.status("row # out of range")
            return
        self._classify(pos)

    def _classify(self, pos):
        """Run the committee on one flow in a thread, then paint the result."""
        self.verdict.configure(text="analyzing ...", fg=MUTED)
        self.truth_btn.configure(state="disabled")

        def worker():
            """Score the row off the UI thread."""
            result = self.detector.classify(pos)
            self.after(0, self._show_result, pos, result)

        threading.Thread(target=worker, daemon=True).start()

    def _show_result(self, pos, r):
        """Paint flow features, votes, fused gauge and verdict."""
        for child in self.flow_grid.winfo_children():
            child.destroy()
        row = self.detector.test.iloc[pos]
        for i, col in enumerate(FLOW_FIELDS):
            if col not in row.index:
                continue
            tk.Label(
                self.flow_grid,
                text=col,
                bg=PANEL,
                fg=MUTED,
                font=("Consolas", 9),
                anchor="w",
            ).grid(row=i, column=0, sticky="w", pady=1)
            tk.Label(
                self.flow_grid,
                text=str(row[col]),
                bg=PANEL,
                fg=TEXT,
                font=("Consolas", 9, "bold"),
                anchor="w",
            ).grid(row=i, column=1, sticky="w", padx=(8, 0), pady=1)

        # verdict banner
        is_attack = r["decision"] == "ATTACK"
        self.verdict.configure(
            text=r["decision"],
            fg="#ffffff",
            bg=ATTACK_BG if is_attack else NORMAL_BG,
        )
        self.vote_line.configure(
            text=f"majority: {r['n_votes']}/5 models voted attack   |   "
            f"fused score: {r['fused']:.2f}   |   "
            f"fusion says: {r['fusion_decision']}",
            fg=TEXT,
        )

        # per-model tiles: name / score / vote
        names = list(r["scores"].keys())
        short = [
            n.replace("Logistic Regression", "LogReg")
            .replace("Random Forest", "RandForest")
            .replace("Decision Tree", "DecTree")
            .replace("Linear SVM", "LinSVM")
            .replace("k-NN (k=5)", "k-NN")
            for n in names
        ]
        for tile, name, score, vote in zip(
            self.tile_labels, short, r["scores"].values(), r["votes"]
        ):
            tile.configure(
                text=f"{name}\n{score:.2f}  {'ATTACK' if vote else 'normal'}",
                bg=ATTACK_BG if vote else NORMAL_BG,
                fg="#ffffff",
            )

        # fused-score gauge with threshold marker
        g = self.gauge
        g.delete("all")
        w = max(g.winfo_width(), 300)
        thr = self.detector.threshold
        score = r["fused"]
        g.create_rectangle(0, 8, w, 26, fill="#0a0f18", outline=EDGE)
        fill_w = int(w * min(score, 1.0))
        g.create_rectangle(
            0,
            8,
            fill_w,
            26,
            fill=RED if score >= thr else GREEN,
            outline="",
        )
        tx = int(w * thr)
        g.create_line(tx, 2, tx, 32, fill=ACCENT, width=2)
        g.create_text(
            tx + 4, 12, text=f"thr {thr:.2f}", fill=ACCENT, font=(FONT, 8), anchor="w"
        )
        self.gauge_text.configure(
            text=f"fused score {score:.3f} - "
            f"{'above' if score >= thr else 'below'} threshold {thr:.2f}",
            fg=TEXT if score >= thr else MUTED,
        )

        self._current = (pos, r)
        self.truth_btn.configure(state="normal")
        self.truth_label.configure(
            text="Decide first, then check - like a real SOC queue.",
            fg=MUTED,
        )

    def _reveal_truth(self):
        """Show the row's real label and whether the committee was right."""
        if not hasattr(self, "_current"):
            return
        r = self._current[1]
        truth_txt = ("attack" if r["truth"] == 1 else "normal") + f"  ({r['family']})"
        correct = r["decision"].lower() == truth_txt.split()[0]
        color = GREEN if correct else RED
        verdict_txt = "correct" if correct else "WRONG - this is the failure case"
        self.truth_label.configure(
            text=f"ground truth: {truth_txt}   ->   committee was {verdict_txt}",
            fg=color,
        )

    # ----------------------------------------------------- performance ----
    def page_performance(self):
        """Binary metrics table, multiclass summary and result charts."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        wrap.columnconfigure(0, weight=3)
        wrap.columnconfigure(1, weight=2)

        left = tk.Frame(wrap, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = tk.Frame(wrap, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        metrics = load_json(METRICS_DIR / "metrics_summary.json", {})
        box, body = self.card(left, "Binary detection - official test set")
        box.pack(fill="x", pady=(0, 10))
        cols = ("model", "acc", "prec", "rec", "f1", "auc")
        tv = ttk.Treeview(body, columns=cols, show="headings", height=8)
        for c, h, w in [
            ("model", "Approach", 180),
            ("acc", "Acc", 62),
            ("prec", "Prec", 62),
            ("rec", "Recall", 62),
            ("f1", "F1", 62),
            ("auc", "AUC", 62),
        ]:
            tv.heading(c, text=h)
            tv.column(c, width=w, anchor="center" if c != "model" else "w")
        tv.tag_configure("best", background="#1d3a2f")
        for name, m in metrics.items():
            auc = m.get("roc_auc")
            auc_txt = "-" if pd.isna(auc) else f"{auc:.3f}"
            tv.insert(
                "",
                "end",
                values=(
                    name,
                    f"{m['accuracy'] * 100:.1f}",
                    f"{m['precision'] * 100:.1f}",
                    f"{m['recall'] * 100:.1f}",
                    f"{m['f1'] * 100:.1f}",
                    auc_txt,
                ),
                tags=("best",) if name == "Score Fusion (avg)" else (),
            )
        tv.pack(fill="x")

        mc = load_json(METRICS_DIR / "multiclass_summary.json", {})
        box2, body2 = self.card(left, "Multiclass - attack family (macro avg)")
        box2.pack(fill="x", pady=(10, 0))
        mc_models = mc.get("models", {})
        if mc_models:
            cols2 = ("model", "acc", "mf1")
            tv2 = ttk.Treeview(body2, columns=cols2, show="headings", height=7)
            for c, h, w in [
                ("model", "Model", 180),
                ("acc", "Acc", 90),
                ("mf1", "Macro-F1", 90),
            ]:
                tv2.heading(c, text=h)
                tv2.column(c, width=w, anchor="center" if c != "model" else "w")
            for name, mm in mc_models.items():
                tv2.insert(
                    "",
                    "end",
                    values=(
                        name,
                        f"{mm.get('accuracy', 0) * 100:.1f}",
                        f"{mm.get('macro_f1', 0):.3f}",
                    ),
                )
            tv2.pack(fill="x")
            tk.Label(
                body2,
                text="Macro-F1 averages all 10 families equally - rare "
                "families (Worms: 44 test rows) weigh the same as "
                "Generic (18,871).",
                bg=PANEL,
                fg=MUTED,
                font=(FONT, 8),
                wraplength=560,
                justify="left",
            ).pack(anchor="w", pady=(6, 0))
        else:
            tk.Label(
                body2, text="run the full experiment to populate", bg=PANEL, fg=MUTED
            ).pack(anchor="w")

        self.chart_label(
            right,
            CHARTS_DIR / "model_comparison.png",
            "Model comparison - accuracy / F1 / recall / ROC-AUC, test set",
            max_w=460,
            max_h=300,
        )
        self.chart_label(
            right,
            CHARTS_DIR / "threshold_curve.png",
            "Validation F1 vs fusion threshold - chosen point 0.55",
            max_w=460,
            max_h=300,
        )
        self.chart_label(
            right,
            CHARTS_DIR / "vote_agreement.png",
            "How many of the 5 models agreed on each test flow",
            max_w=460,
            max_h=260,
        )

    # ---------------------------------------------------- error analysis ---
    def page_error_analysis(self):
        """Missed attacks / false alarms by family + vote-band table."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        wrap.columnconfigure(0, weight=2)
        wrap.columnconfigure(1, weight=1)

        ea = load_json(METRICS_DIR / "error_analysis.json", {})
        left = tk.Frame(wrap, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = tk.Frame(wrap, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        kpis = tk.Frame(left, bg=BG)
        kpis.pack(fill="x", pady=(0, 10))
        for i, (lab, val, sub) in enumerate(
            [
                (
                    "Attacks missed",
                    f"{ea.get('missed_attacks', '?'):,}",
                    "fusion @ 0.55",
                ),
                (
                    "False alarms",
                    f"{ea.get('false_alarms', '?'):,}",
                    "normal flagged attack",
                ),
                (
                    "Voting misses",
                    f"{ea.get('majority_missed_attacks', '?'):,}",
                    "3/5 committee",
                ),
            ]
        ):
            self.kpi(kpis, lab, val, sub).grid(
                row=0,
                column=i,
                sticky="nsew",
                padx=(0 if i == 0 else 8, 0),
            )
            kpis.columnconfigure(i, weight=1)

        box, body = self.card(
            left,
            "Missed attacks by family",
            "fusion detector, official test set",
        )
        box.pack(fill="both", expand=True)
        cols = ("family", "support", "missed", "recall")
        tv = ttk.Treeview(body, columns=cols, show="headings", height=10)
        for c, h, w in [
            ("family", "Family", 140),
            ("support", "Test rows", 90),
            ("missed", "Missed", 80),
            ("recall", "Recall", 90),
        ]:
            tv.heading(c, text=h)
            tv.column(c, width=w, anchor="center" if c != "family" else "w")
        for f in ea.get("by_family", []):
            rec = f.get("family_recall")
            tv.insert(
                "",
                "end",
                values=(
                    f["family"],
                    f"{f['test_support']:,}",
                    f"{f['missed']:,}",
                    f"{rec * 100:.1f}%" if rec is not None else "-",
                ),
                tags=("miss",) if f["missed"] > 50 else (),
            )
        tv.tag_configure("miss", background="#3a2230")
        tv.pack(fill="both", expand=True)

        box2, body2 = self.card(
            right,
            "What it means for an analyst",
            "the security reading of the numbers",
        )
        box2.pack(fill="both", expand=True)
        txt = (
            "Fuzzers are the weak spot: 719 of 6,062 were missed "
            "(88.1% recall) - low-and-slow probing blends into normal "
            "traffic, so an analyst should treat low-confidence alerts "
            "on interactive services as worth a second look.\n\n"
            "Bulk families are near-perfect: Generic 99.99%, DoS 99.85%, "
            "Exploits 99.61% - the detector reliably catches the noisy, "
            "high-volume attacks that dominate real incidents.\n\n"
            "The 10,929 false alarms (~30% of normal test flows) are the "
            "cost of 98.2% recall - at this threshold the SOC queue stays "
            "busy, which is why the threshold was tuned on validation "
            "data rather than picked by feel.\n\n"
            "Rare families (Worms: 44 test rows, Shellcode: 378) have almost "
            "no training support - 1 Worm and 5 Shellcodes slipped through; "
            "this is the stated limitation, not a bug."
        )
        tk.Label(
            body2,
            text=txt,
            bg=PANEL,
            fg=TEXT,
            font=(FONT, 9),
            wraplength=420,
            justify="left",
        ).pack(anchor="w", fill="both", expand=True)

        bands = ea.get("vote_bands", [])
        if bands:
            box3, body3 = self.card(
                self.page,
                "Agreement vs correctness",
                "how many models flagged each flow, and the outcome",
            )
            box3.pack(fill="x", pady=(10, 0))
            for b in bands:
                tk.Label(
                    body3,
                    text=f"{b['votes']}/5 votes attack: {b['records']:,} "
                    f"flows -> {b['missed_attacks']:,} missed attacks, "
                    f"{b['false_alarms']:,} false alarms",
                    bg=PANEL,
                    fg=MUTED,
                    font=("Consolas", 8),
                    anchor="w",
                ).pack(anchor="w", pady=1)

    # -------------------------------------------------------- run ---------
    def page_run_pipeline(self):
        """Buttons that launch pipeline stages + live console output."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        box, body = self.card(
            wrap,
            "Pipeline stages",
            "Each button runs one src/ script; output appears below",
        )
        box.pack(fill="x", pady=(0, 10))
        for label, cmd in RUN_COMMANDS:
            tk.Button(
                body,
                text=label,
                command=lambda c=cmd: self._run(c),
                bg=ACCENT,
                fg="#FFFFFF",
                relief="flat",
                font=(FONT, 10, "bold"),
                padx=12,
                pady=6,
                cursor="hand2",
            ).pack(anchor="w", pady=3)
        tk.Button(
            body,
            text="Open results folder",
            relief="flat",
            bg=PANEL,
            fg=TEXT,
            font=(FONT, 10),
            padx=12,
            pady=5,
            command=lambda: self.open_path(RESULTS),
        ).pack(anchor="w", pady=(10, 0))

        box2, body2 = self.card(wrap, "Console")
        box2.pack(fill="both", expand=True)
        self.console = tk.Text(
            body2,
            bg="#0a0f18",
            fg="#9fb3c8",
            insertbackground=TEXT,
            relief="flat",
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
        )
        sb = ttk.Scrollbar(body2, command=self.console.yview)
        self.console.configure(yscrollcommand=sb.set)
        self.console.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._log(
            "Ready. The full experiment retrains everything and takes "
            "several minutes; demo.py alone is enough for a quick check "
            "once results/models/ exists."
        )

    def _log(self, text):
        """Append a line to the console widget."""
        self.console.configure(state="normal")
        self.console.insert("end", text + "\n")
        self.console.see("end")
        self.console.configure(state="disabled")

    def _run(self, cmd):
        """Run a pipeline script in a background thread, stream its output."""
        self._log(f"\n$ {' '.join(cmd)}\n")

        def worker():
            """Run the pipeline subprocess and stream stdout to the console."""
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                self.after(0, self._log, line.rstrip())
            self.after(0, self._log, f"[exit code {proc.wait()}]")

        threading.Thread(target=worker, daemon=True).start()

    # -------------------------------------------------------- about ------
    def page_about(self):
        """Project summary, team, reproduce command and document links."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        wrap.columnconfigure(0, weight=1)
        wrap.columnconfigure(1, weight=1)

        left = tk.Frame(wrap, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = tk.Frame(wrap, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        box, body = self.card(left, "The project")
        box.pack(fill="x", pady=(0, 10))
        tk.Label(
            body,
            text="Can five classical classifiers, fused into one committee, "
            "detect network intrusions better than any single model?\n\n"
            "Dataset : UNSW-NB15 (official split, 175,341 train / "
            "82,332 test flows)\n"
            "Task    : binary attack detection + 10-family multiclass\n"
            "Models  : Logistic Regression, k-NN, Linear SVM, "
            "Decision Tree, Random Forest\n"
            "Fusion  : majority voting (3/5) + score averaging @ 0.55\n"
            "Best    : fusion F1 88.3%, recall 98.2%, ROC-AUC 0.977",
            bg=PANEL,
            fg=TEXT,
            font=(FONT, 10),
            justify="left",
            wraplength=520,
        ).pack(anchor="w")

        box2, body2 = self.card(left, "Reproduce the main result")
        box2.pack(fill="x", pady=(10, 0))
        tk.Label(
            body2,
            text="$ pip install -r requirements.txt\n"
            "$ python src/pipeline.py      # ~15 min, writes results/\n"
            "$ python src/demo.py          # live committee demo\n\n"
            "Seed 42 is fixed in src/config.py - a rerun gives the "
            "same numbers. The submission tag on GitHub contains "
            "exactly this code.",
            bg="#0a0f18",
            fg="#9fb3c8",
            font=("Consolas", 9),
            justify="left",
            padx=10,
            pady=8,
        ).pack(fill="x")
        tk.Button(
            body2,
            text="Copy reproduce command",
            command=lambda: (
                self.clipboard_clear()
                or self.clipboard_append("python src/pipeline.py")
            ),
            bg=PANEL,
            fg=ACCENT,
            relief="flat",
            font=(FONT, 9),
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(anchor="w", pady=(8, 0))

        box3, body3 = self.card(right, "Team Masters")
        box3.pack(fill="x", pady=(0, 10))
        for name, role in [
            ("Adham Sobhy", "lead - pipeline, fusion, report, integration"),
            ("Maged", "LR / SVM / k-NN training, metrics & evaluation"),
            ("Yassin Sameh", "Random Forest, voting + score fusion, charts"),
            ("Yassin Farrag", "explainability, dataset docs, references"),
        ]:
            row = tk.Frame(body3, bg=PANEL)
            row.pack(fill="x", pady=3)
            tk.Label(
                row,
                text=name,
                bg=PANEL,
                fg=TEXT,
                width=16,
                anchor="w",
                font=(FONT, 10, "bold"),
            ).pack(side="left")
            tk.Label(row, text=role, bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(
                side="left"
            )

        box4, body4 = self.card(right, "Documents", "open or reveal in Explorer")
        box4.pack(fill="both", expand=True)
        for label, path in DOC_FILES:
            row = tk.Frame(body4, bg=PANEL)
            row.pack(fill="x", pady=3)
            exists = Path(path).exists()
            tk.Label(
                row,
                text=label,
                bg=PANEL,
                fg=TEXT if exists else MUTED,
                width=34,
                anchor="w",
                font=(FONT, 9),
            ).pack(side="left")
            tk.Label(
                row,
                text="found" if exists else "missing",
                bg=PANEL,
                fg=GREEN if exists else RED,
                width=8,
                font=(FONT, 8),
            ).pack(side="left")
            tk.Button(
                row,
                text="Open",
                relief="flat",
                bg=PANEL,
                fg=ACCENT,
                font=(FONT, 9),
                padx=8,
                command=lambda p=path: self.open_path(p),
            ).pack(side="right")


if __name__ == "__main__":
    App().mainloop()
