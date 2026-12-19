"""IDS console - a security-operations style app for the UNSW-NB15 detector.

Run:  python src/gui.py        (or double-click launch_gui.bat)

Pages:
  Dashboard       headline KPIs + charts drawn live from results/ data
  Analyze Flow    pick a real test flow and watch the 5-model committee vote,
                  with the fused score against the tuned threshold - the
                  detector itself, running in-process from results/models/
  Charts          on-demand matplotlib figures (zoom/pan/save toolbar);
                  ROC and PR re-score the test set on first use (~30 s)
  Tables          on-demand browser for every CSV/JSON the run produced
  Error Analysis  missed attacks / false alarms by family, drawn live
  Run Pipeline    launch pipeline stages and watch the console
  About           project, team, reproduce command, documents

Charts are generated in the GUI with matplotlib's TkAgg backend - no static
images. Only stdlib tkinter, pandas, matplotlib and the project's own
modules are used, so every line can be explained at the viva.
"""

import json
import random
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

# TkAgg must be selected before pyplot is imported anywhere in the process.
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from . import committee
from . import demo
from . import gui_charts
from .config import (
    CAT_COLS,
    DROP_COLS,
    METRICS_DIR,
    RESULTS,
    ROOT,
    SEED,
    TABLES_DIR,
    TEST_CSV,
)
from .models import model_scores

# ---------------------------------------------------------------- theme ----
BG, PANEL, EDGE = "#0d1420", "#131c2b", "#22304a"
TEXT, MUTED, ACCENT = "#e8eef7", "#8fa3bf", "#3fb1e8"
GREEN, RED = "#46c78c", "#e35d6a"
ATTACK_BG, NORMAL_BG = "#4a1d24", "#14382a"
FONT = "Segoe UI"

PAGES = [
    "Dashboard",
    "Analyze Flow",
    "Charts",
    "Tables",
    "Error Analysis",
    "Run Pipeline",
    "About",
]

PAGE_SUBS = {
    "Dashboard": "Headline results measured on the held-out test set",
    "Analyze Flow": "Run the trained committee on real UNSW-NB15 test flows",
    "Charts": "Generate any figure live from the results data",
    "Tables": "Browse every metric table the experiment produced",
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

MAX_TABLE_ROWS = 500  # Treeview stays responsive; note shows the true count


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

    def _load(self):
        """Do the actual loading; raises on any failure."""
        test = pd.read_csv(TEST_CSV)
        num_cols = [c for c in test.columns if c not in DROP_COLS + CAT_COLS]
        pre, models, threshold = committee.load_committee()
        self.test, self.num_cols = test, num_cols
        self.pre, self.models, self.threshold = pre, models, threshold
        self.state = "ready"

    def load(self):
        """Synchronous load for worker threads; no-op if already ready."""
        if self.state != "ready":
            self._load()

    def load_async(self, on_done):
        """Load committee + test CSV in a thread; call on_done() when finished."""
        if self.state in ("loading", "ready"):
            on_done()
            return
        self.state = "loading"

        def worker():
            """Do the slow I/O off the UI thread, then report the outcome."""
            try:
                self._load()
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
        self.rng = random.Random(SEED)
        self._scores = None  # cached test-set scores for ROC/PR charts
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
        s.configure("TCombobox", fieldbackground=PANEL, background=PANEL)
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
        tk.Label(box, text=sub or " ", bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(
            anchor="w", padx=12, pady=(0, 10)
        )
        return box

    def embed_chart(self, parent, fig):
        """Draw a matplotlib Figure into a Tk frame with zoom/pan/save bar."""
        for child in parent.winfo_children():
            child.destroy()
        canvas = FigureCanvasTkAgg(fig, master=parent)
        toolbar = NavigationToolbar2Tk(canvas, parent)
        toolbar.update()
        canvas.get_tk_widget().pack(fill="both", expand=True)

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

    # ------------------------------------------------ score provider ------
    def _score_fn(self):
        """Return cached per-model + fused scores on the whole test set.

        Runs inside a worker thread for the heavy charts. First call loads
        the committee (if needed) and scores 82,332 flows through all five
        models - about 30 s, mostly k-NN. The result is cached.
        """
        if self._scores is not None:
            return self._scores
        self.detector.load()  # sync; raises with a readable message
        det = self.detector
        X = det.pre.transform(det.test[CAT_COLS + det.num_cols]).astype(np.float32)
        scores = {name: model_scores(model, X) for name, model in det.models.items()}
        fused = np.mean(list(scores.values()), axis=0)
        self._scores = {
            "y": det.test["label"].astype(int).to_numpy(),
            "scores": scores,
            "fused": fused,
            "threshold": det.threshold,
        }
        return self._scores

    # -------------------------------------------------------- pages ------
    def page_dashboard(self):
        """KPI tiles + two charts generated live from results/ data."""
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
                row=0,
                column=i,
                sticky="nsew",
                padx=(0 if i == 0 else 8, 0),
            )
            kpis.columnconfigure(i, weight=1)

        cols = tk.Frame(wrap, bg=BG)
        cols.pack(fill="both", expand=True)
        for i, (key, title) in enumerate(
            [
                ("metrics_bars", "All approaches - test metrics"),
                (
                    "confusion:Score Fusion (avg)",
                    "Confusion matrix - score fusion @ 0.55",
                ),
            ]
        ):
            box, body = self.card(cols, title)
            box.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            cols.columnconfigure(i, weight=1)
            self._draw_chart(body, key)

        tk.Label(
            wrap,
            text=f"Run metadata: {meta.get('encoded_feature_count', '?')} "
            f"encoded features - generated "
            f"{meta.get('generated_at', 'n/a')}",
            bg=BG,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(anchor="w", pady=(8, 0))

    def _draw_chart(self, parent, key, on_done=None):
        """Build a gui_charts figure in a thread, embed it when ready."""
        busy = tk.Label(
            parent,
            text="drawing ...",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
        )
        busy.pack(anchor="w", pady=20)

        def worker():
            """Build the figure off the UI thread (CSV reads can take seconds)."""
            try:
                fig = gui_charts.build(key, self._score_fn)
                err = None
            except Exception as exc:  # noqa: BLE001 - show, don't crash
                fig, err = None, exc
            self.after(0, self._embed_result, parent, busy, fig, err, on_done)

        threading.Thread(target=worker, daemon=True).start()

    def _embed_result(self, parent, busy, fig, err, on_done):
        """Replace the 'drawing' note with the figure or the error."""
        busy.destroy()
        if err is not None:
            tk.Label(
                parent,
                text=f"chart failed: {err}",
                bg=PANEL,
                fg=RED,
                font=(FONT, 9),
                wraplength=600,
                justify="left",
            ).pack(anchor="w", pady=20)
        else:
            self.embed_chart(parent, fig)
        if on_done:
            on_done()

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
        tk.Label(
            self.flow_grid,
            text="Pick a flow to inspect its features.",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(anchor="w", pady=8)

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
        self.gauge.bind("<Configure>", lambda _e: self._draw_gauge())
        self.gauge_text = tk.Label(
            body4,
            text="",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
            pady=4,
        )
        self.gauge_text.pack(fill="x")
        self._gauge_score = None
        self._gauge_thr = 0.5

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

        self._gauge_score = r["fused"]
        self._gauge_thr = self.detector.threshold
        self._draw_gauge()

        self._current = (pos, r)
        self.truth_btn.configure(state="normal")
        self.truth_label.configure(
            text="Decide first, then check - like a real SOC queue.",
            fg=MUTED,
        )

    def _draw_gauge(self):
        """Redraw the fused-score bar with the threshold marker."""
        if self._gauge_score is None:
            return
        g = self.gauge
        g.delete("all")
        w = max(g.winfo_width(), 300)
        score, thr = self._gauge_score, self._gauge_thr
        g.create_rectangle(0, 8, w, 26, fill="#0a0f18", outline=EDGE)
        g.create_rectangle(
            0,
            8,
            int(w * min(score, 1.0)),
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
            f"{'above' if score >= thr else 'below'} "
            f"threshold {thr:.2f}",
            fg=TEXT if score >= thr else MUTED,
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

    # -------------------------------------------------------- charts ------
    def page_charts(self):
        """Pick any figure from the dropdown and generate it live."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)

        box, body = self.card(
            wrap,
            "Generate a chart",
            "drawn live from results/ - use the toolbar to zoom or save",
        )
        box.pack(fill="x", pady=(0, 10))
        ctrls = tk.Frame(body, bg=PANEL)
        ctrls.pack(fill="x")
        self.chart_choices = gui_charts.chart_choices()
        self.chart_var = tk.StringVar(value=self.chart_choices[0][1])
        cb = ttk.Combobox(
            ctrls,
            textvariable=self.chart_var,
            state="readonly",
            values=[label for _, label in self.chart_choices],
            width=72,
        )
        cb.pack(side="left", padx=(0, 10))
        tk.Button(
            ctrls,
            text="Generate",
            command=self._generate_chart,
            bg=ACCENT,
            fg="#FFFFFF",
            relief="flat",
            font=(FONT, 10, "bold"),
            padx=14,
            pady=5,
            cursor="hand2",
        ).pack(side="left")
        self.chart_status = tk.Label(ctrls, text="", bg=PANEL, fg=MUTED, font=(FONT, 9))
        self.chart_status.pack(side="left", padx=12)

        self.chart_host = tk.Frame(wrap, bg=BG)
        self.chart_host.pack(fill="both", expand=True, pady=(10, 0))
        tk.Label(
            self.chart_host,
            text="Pick a chart and press Generate - ROC and PR curves "
            "score all 82k test flows on first use (~30 s, then cached).",
            bg=BG,
            fg=MUTED,
            font=(FONT, 10),
        ).pack(anchor="w", pady=30)

    def _generate_chart(self):
        """Look up the selected label and draw it in a worker thread."""
        label = self.chart_var.get()
        key = next((k for k, lab in self.chart_choices if lab == label), None)
        if key is None:
            self.status("unknown chart")
            return
        for child in self.chart_host.winfo_children():
            child.destroy()
        host = tk.Frame(self.chart_host, bg=BG)
        host.pack(fill="both", expand=True)
        self.chart_status.configure(
            text="scoring test set ..." if key in gui_charts.HEAVY else "drawing ...",
            fg=ACCENT,
        )

        def worker():
            """Build the figure off the UI thread."""
            try:
                fig = gui_charts.build(key, self._score_fn)
                err = None
            except Exception as exc:  # noqa: BLE001 - show, don't crash
                fig, err = None, exc
            self.after(0, self._chart_done, host, fig, err)

        threading.Thread(target=worker, daemon=True).start()

    def _chart_done(self, host, fig, err):
        """Embed the finished figure (or the error) into the chart host."""
        self.chart_status.configure(text="", fg=MUTED)
        for child in host.winfo_children():
            child.destroy()
        if err is not None:
            tk.Label(
                host,
                text=f"chart failed: {err}",
                bg=BG,
                fg=RED,
                font=(FONT, 10),
                wraplength=800,
                justify="left",
            ).pack(anchor="w", pady=30)
        else:
            self.embed_chart(host, fig)

    # -------------------------------------------------------- tables ------
    def page_tables(self):
        """Pick any results table (CSV or JSON) and browse it."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)

        box, body = self.card(
            wrap,
            "Open a table",
            "every CSV in results/tables/ and JSON in results/metrics/",
        )
        box.pack(fill="x", pady=(0, 10))
        ctrls = tk.Frame(body, bg=PANEL)
        ctrls.pack(fill="x")
        sources = sorted(TABLES_DIR.glob("*.csv")) + sorted(METRICS_DIR.glob("*.json"))
        labels = [p.name for p in sources]
        self.table_var = tk.StringVar(value=labels[0] if labels else "")
        cb = ttk.Combobox(
            ctrls,
            textvariable=self.table_var,
            state="readonly",
            values=labels,
            width=48,
        )
        cb.pack(side="left", padx=(0, 10))
        tk.Button(
            ctrls,
            text="Load",
            command=self._load_table,
            bg=ACCENT,
            fg="#FFFFFF",
            relief="flat",
            font=(FONT, 10, "bold"),
            padx=14,
            pady=5,
            cursor="hand2",
        ).pack(side="left")
        self.table_status = tk.Label(ctrls, text="", bg=PANEL, fg=MUTED, font=(FONT, 9))
        self.table_status.pack(side="left", padx=12)

        self.table_host = tk.Frame(wrap, bg=BG)
        self.table_host.pack(fill="both", expand=True, pady=(10, 0))
        if labels:
            self._load_table()

    def _load_table(self):
        """Parse the selected file and fill the Treeview (in a thread)."""
        name = self.table_var.get()
        path = next(
            (
                p
                for p in list(TABLES_DIR.glob("*.csv"))
                + list(METRICS_DIR.glob("*.json"))
                if p.name == name
            ),
            None,
        )
        if path is None:
            self.table_status.configure(text="file not found", fg=RED)
            return
        self.table_status.configure(text="loading ...", fg=ACCENT)
        for child in self.table_host.winfo_children():
            child.destroy()

        def worker():
            """Read + flatten the file off the UI thread."""
            try:
                rows, cols = self._read_table(path)
                err = None
            except Exception as exc:  # noqa: BLE001 - show, don't crash
                rows, cols, err = None, None, exc
            self.after(0, self._show_table, rows, cols, err, name)

        threading.Thread(target=worker, daemon=True).start()

    def _read_table(self, path):
        """Return (columns, rows) for a CSV or JSON results file.

        CSVs become one column per field. JSON is flattened: a list of
        records becomes rows, a dict of dicts becomes a named index, and
        anything else becomes a two-column key/value view.
        """
        if path.suffix == ".csv":
            df = pd.read_csv(path)
            df = df.fillna("")
            return list(df.columns), df.values.tolist()
        data = json.loads(path.read_text())
        return self._json_rows(data)

    def _json_rows(self, data):
        """Flatten a JSON document into (columns, rows) for the Treeview."""
        if isinstance(data, list) and data and isinstance(data[0], dict):
            cols = list(dict.fromkeys(k for r in data for k in r))
            rows = [[self._cell(r.get(c)) for c in cols] for r in data]
            return cols, rows
        if isinstance(data, dict):
            dicts = {k: v for k, v in data.items() if isinstance(v, dict)}
            if dicts:
                cols = list(dict.fromkeys(k for v in dicts.values() for k in v))
                rows = [
                    [name] + [self._cell(v.get(c)) for c in cols]
                    for name, v in dicts.items()
                ]
                return ["approach"] + cols, rows
            return ["key", "value"], [[k, self._cell(v)] for k, v in data.items()]
        return ["value"], [[self._cell(data)]]

    @staticmethod
    def _cell(value):
        """Render one JSON/CSV value as a short display string."""
        if isinstance(value, float):
            return f"{value:.4f}".rstrip("0").rstrip(".")
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return f"[{len(value)} records]"
        if isinstance(value, (dict, list)):
            text = json.dumps(value)
            return text if len(text) <= 60 else text[:57] + "..."
        return "" if value is None else str(value)

    def _show_table(self, rows, cols, err, name):
        """Fill the Treeview with the parsed rows."""
        self.table_status.configure(text="", fg=MUTED)
        for child in self.table_host.winfo_children():
            child.destroy()
        if err is not None:
            tk.Label(
                self.table_host,
                text=f"failed: {err}",
                bg=BG,
                fg=RED,
                font=(FONT, 10),
                wraplength=800,
            ).pack(anchor="w", pady=20)
            return
        total = len(rows)
        shown = rows[:MAX_TABLE_ROWS]
        frame = tk.Frame(self.table_host, bg=BG)
        frame.pack(fill="both", expand=True)
        tv = ttk.Treeview(frame, columns=cols, show="headings")
        for c in cols:
            tv.heading(c, text=c)
            tv.column(c, width=110, anchor="w", stretch=True)
        for row in shown:
            tv.insert("", "end", values=row)
        sb = ttk.Scrollbar(frame, command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        tv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        note = f"{name}: {total:,} rows"
        if total > MAX_TABLE_ROWS:
            note += f" (showing first {MAX_TABLE_ROWS:,})"
        self.table_status.configure(text=note, fg=MUTED)

    # ---------------------------------------------------- error analysis ---
    def page_error_analysis(self):
        """Missed attacks / false alarms by family + live recall chart."""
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

        chart_box, chart_body = self.card(
            right, "Family recall", "generated from error_by_family.csv"
        )
        chart_box.pack(fill="x", pady=(0, 10))
        self._draw_chart(chart_body, "error_by_family")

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
            "Rare families (Worms: 44 test rows, Shellcode: 378) have "
            "almost no training support - 1 Worm and 5 Shellcodes slipped "
            "through; this is the stated limitation, not a bug."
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
            """Run the pipeline subprocess and stream stdout to console."""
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
