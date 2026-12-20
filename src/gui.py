"""UNSW-NB15 IDS console - a customtkinter desktop app.

Run:  python src/gui.py        (or double-click launch_gui.bat)

Pages
  Dashboard       headline KPIs, live charts, insights, explainability summary
  Analyze Flow    score real test flows with the five-model committee
  My Data         train the same 5 models on the user's own train/test CSVs
  Charts          figures generated live from the active dataset (no saved PNGs)
  Tables          searchable/sortable browser for every metric table and JSON
  Error Analysis  missed attacks / false alarms by family, vote band and threshold
  Explainability  global importances + per-flow permutation explanations
  Run Pipeline    run pipeline.py in-process with stage progress and a live log

The app never uses a static PNG: every figure is drawn with matplotlib on
demand. The About page was removed on purpose - the dashboard carries the
project context and the run page carries the provenance.
"""

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import customtkinter as ctk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gui_charts
import pipeline
from config import (
    CUSTOM_METRICS,
    CUSTOM_ROOT,
    CUSTOM_TABLES,
    METRICS_DIR,
    RESULTS,
    TABLES_DIR,
    TARGET,
)
from gui_session import Session

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ---------------------------------------------------------------- theme ----
BG, SURFACE, SURFACE2 = "#0b1020", "#121a2e", "#182238"
BORDER, TEXT, MUTED = "#26344d", "#e9eef8", "#93a4bd"
ACCENT, ACCENT2 = "#4da6ff", "#7c5cff"
GREEN, RED, AMBER = "#34d399", "#f87171", "#fbbf24"
FONT = "Segoe UI"


def _font(size, weight="normal"):
    return ctk.CTkFont(family=FONT, size=size, weight=weight)














PAGES = {
    "dashboard": "Dashboard",
    "analyze": "Analyze Flow",
    "mydata": "My Data",
    "charts": "Charts",
    "tables": "Tables",
    "errors": "Error Analysis",
    "explain": "Explainability",
    "pipeline": "Run Pipeline",
}
PAGE_SUBS = {
    "dashboard": "Headline results, live figures and the security read",
    "analyze": "Run the five-model committee on real test flows",
    "mydata": "Train the same five models on your own train/test CSVs",
    "charts": "Generate figures live from the active dataset",
    "tables": "Search, sort and inspect every metric table and JSON",
    "errors": "Missed attacks, false alarms, vote bands and operating points",
    "explain": "Global importances and per-flow permutation explanations",
    "pipeline": "Run the experiment in-process with stage progress",
}

MAX_TABLE_ROWS = 500
FLOW_FIELDS = [
    "dur", "proto", "service", "state", "sbytes", "dbytes", "rate", "sttl",
    "dttl", "sload", "dload", "sinpkt", "dinpkt", "tcprtt", "synack",
    "ct_state_ttl", "ct_dst_ltm", "ct_srv_dst",
]
STAGES = [
    ("load", "Load data"),
    ("prep", "Preprocess (train-only fit)"),
    ("train", "Train and evaluate 5 models"),
    ("ensembles", "Majority voting + score fusion"),
    ("explain", "Explainability"),
    ("tune", "Threshold tuning"),
    ("multiclass", "Multiclass extension"),
    ("save", "Save artefacts + charts"),
    ("charts", "Export figures/tables"),
    ("done", "Complete"),
]
_STAGE_FRACTION = {key: i / max(len(STAGES) - 1, 1) for i, (key, _) in enumerate(STAGES)}


class App(ctk.CTk):
    """Main window: sidebar navigation, header, one page at a time."""

    def __init__(self):
        """Build the window shell, theme, session handle and first page."""
        super().__init__()
        self.F_TITLE = _font(24, "bold")
        self.F_H1 = _font(19, "bold")
        self.F_BODY = _font(13)
        self.F_BODY_BOLD = _font(13, "bold")
        self.F_SMALL = _font(12)
        self.F_SMALL_BOLD = _font(12, "bold")
        self.F_MICRO = _font(10)
        self.F_MONO = _font(12)
        self.F_MONO_BOLD = _font(12, "bold")
        self.F_NAV = _font(13)
        self.F_NAV_BOLD = _font(13, "bold")
        self.title("UNSW-NB15 IDS Console - Team Masters")
        self.geometry("1420x900")
        self.minsize(1180, 760)
        self.configure(fg_color=BG)
        self.report_callback_exception = self._report_exception

        self.session = Session()
        self.rng = np.random.RandomState(42)
        self.current = "dashboard"
        self._ui_q = queue.Queue()
        self._busy = False
        self._last = None
        self._explain_token = 0
        self._current_chart = None
        self._table_rows = []
        self._table_cols = []
        self._table_sort = None
        self._table_desc = False
        self._table_map = {}
        self._table_buttons = {}
        self._table_name = None
        self._table_token = 0
        self._chart_token = 0

        self._style()
        self._build_chrome()
        self.after(120, self._boot)
        self.after(100, self._poll_ui)

    # ---------------------------------------------------------- chrome ----
    def _style(self):
        """Global ttk styling for tables and scrollbars."""
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background=SURFACE,
            fieldbackground=SURFACE,
            foreground=TEXT,
            rowheight=30,
            borderwidth=0,
            font=(FONT, 11),
        )
        style.configure(
            "Treeview.Heading",
            background=SURFACE2,
            foreground=TEXT,
            relief="flat",
            font=(FONT, 11, "bold"),
        )
        style.map(
            "Treeview",
            background=[("selected", "#24406b")],
            foreground=[("selected", TEXT)],
        )
        style.configure("Vertical.TScrollbar", background=SURFACE2, troughcolor=BG)

    def _build_chrome(self):
        """Sidebar + header + scrollable page holder."""
        side = ctk.CTkFrame(self, width=248, fg_color=SURFACE, corner_radius=0, border_width=0)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        ctk.CTkLabel(side, text="IDS", font=_font(28, "bold"), text_color=ACCENT).pack(
            anchor="w", padx=20, pady=(26, 0)
        )
        ctk.CTkLabel(side, text="UNSW-NB15 Console", font=self.F_H1, text_color=TEXT).pack(
            anchor="w", padx=20
        )
        ctk.CTkLabel(
            side,
            text="Team Masters · intrusion detection",
            font=self.F_SMALL,
            text_color=MUTED,
            wraplength=210,
            justify="left",
        ).pack(anchor="w", padx=20, pady=(2, 12))
        ctk.CTkFrame(side, height=1, fg_color=BORDER).pack(fill="x", padx=18, pady=6)

        ctk.CTkLabel(side, text="NAVIGATION", font=self.F_MICRO, text_color=MUTED).pack(
            anchor="w", padx=24, pady=(12, 6)
        )
        self.nav = {}
        for key, label in PAGES.items():
            btn = ctk.CTkButton(
                side,
                text=label,
                fg_color="transparent",
                hover_color=SURFACE2,
                text_color=MUTED,
                font=self.F_NAV,
                anchor="w",
                height=40,
                corner_radius=10,
                border_width=0,
                command=lambda k=key: self.show_page(k),
            )
            btn.pack(fill="x", padx=12, pady=2)
            self.nav[key] = btn

        side.columnconfigure(0, weight=1)
        side.rowconfigure(4, weight=1)

        card = ctk.CTkFrame(side, fg_color=SURFACE2, corner_radius=12, border_width=1, border_color=BORDER)
        card.pack(fill="x", padx=16, pady=(12, 8))
        ctk.CTkLabel(card, text="DATA SOURCE", font=self.F_MICRO, text_color=MUTED).pack(
            anchor="w", padx=12, pady=(10, 2)
        )
        self.source_name = ctk.CTkLabel(
            card, text="Loading...", font=self.F_SMALL_BOLD, text_color=TEXT,
            wraplength=200, justify="left",
        )
        self.source_name.pack(anchor="w", padx=12)
        self.source_meta = ctk.CTkLabel(
            card, text="", font=self.F_MICRO, text_color=MUTED, wraplength=200, justify="left"
        )
        self.source_meta.pack(anchor="w", padx=12, pady=(2, 10))

        btns = ctk.CTkFrame(side, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=(0, 10))
        ctk.CTkButton(
            btns, text="Run pipeline", height=32, command=lambda: self.show_page("pipeline")
        ).pack(fill="x", pady=3)
        ctk.CTkButton(
            btns, text="Use my own CSVs", height=32, fg_color=SURFACE2,
            hover_color="#22314c", command=lambda: self.show_page("mydata"),
        ).pack(fill="x", pady=3)

        main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0, border_width=0)
        main.pack(side="left", fill="both", expand=True)
        head = ctk.CTkFrame(main, fg_color=BG)
        head.pack(fill="x", padx=22, pady=(18, 4))
        self.page_title = ctk.CTkLabel(head, text="", font=self.F_TITLE, text_color=TEXT, anchor="w")
        self.page_title.pack(anchor="w")
        self.page_sub = ctk.CTkLabel(head, text="", font=self.F_BODY, text_color=MUTED, anchor="w")
        self.page_sub.pack(anchor="w", pady=(2, 0))

        self.status_pill = ctk.CTkLabel(
            head, text="Ready", font=self.F_SMALL_BOLD, text_color=GREEN,
            fg_color=SURFACE2, corner_radius=12, padx=12, pady=6,
        )
        self.status_pill.pack(side="right", pady=(14, 0))

        self.content = ctk.CTkScrollableFrame(
            main,
            fg_color=BG,
            corner_radius=0,
            scrollbar_button_color=SURFACE2,
            scrollbar_button_hover_color=ACCENT,
        )
        self.content.pack(fill="both", expand=True, padx=18, pady=(8, 18))

    def _boot(self):
        """Load the saved project committee/artifacts, then show the dashboard."""
        self._status("Loading committee and test set ...")

        def work():
            """Load models off the UI thread so the window stays responsive."""
            try:
                self.session.load_project()
                self._post(self._boot_done, None)
            except Exception as exc:  # noqa: BLE001 - surface a friendly error
                self._post(self._boot_failed, str(exc))

        threading.Thread(target=work, daemon=True).start()
        self.show_page("dashboard")

    def _boot_done(self, _unused):
        """UI-thread callback after the committee finishes loading."""
        self._update_source_card()
        self._status("Project data loaded · results/")
        if self.current == "dashboard":
            self.show_page("dashboard")

    def _boot_failed(self, msg):
        """UI-thread callback when the committee cannot be loaded."""
        self._status(f"Project data not loaded: {msg}")
        self.show_page("dashboard")

    def _log_crash(self, where, exc):
        """Append a UI-thread crash to results/gui_errors.log for debugging."""
        try:
            path = RESULTS / "gui_errors.log"
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"\n=== {where} ===\n{exc}\n")
        except OSError:
            pass

    def _poll_ui(self):
        """Run UI callbacks posted by worker threads."""
        try:
            while True:
                fn, args = self._ui_q.get_nowait()
                try:
                    fn(*args)
                except Exception as exc:  # noqa: BLE001 - keep the UI alive
                    import traceback

                    traceback.print_exc()
                    self._log_crash(getattr(fn, "__name__", str(fn)), exc)
        except queue.Empty:
            pass
        finally:
            self.after(80, self._poll_ui)

    def _post(self, fn, *args):
        """Thread-safe UI callback."""
        self._ui_q.put((fn, args))

    def _report_exception(self, exc, val, tb):
        """Tk event-handler hook: log crashes instead of dying silently."""
        import traceback

        text = "".join(traceback.format_exception(exc, val, tb))
        try:
            path = RESULTS / "gui_errors.log"
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"\n=== tk callback ===\n{text}\n")
        except OSError:
            pass
        messagebox.showerror("UI error", f"Something went wrong - details saved to {path}")

    def show_page(self, key):
        """Swap the content area to the named page and highlight nav."""
        self.current = key
        self._explain_token += 1
        for child in self.content.winfo_children():
            child.destroy()
        for name, btn in self.nav.items():
            active = name == key
            btn.configure(
                fg_color=SURFACE2 if active else "transparent",
                text_color=ACCENT if active else MUTED,
                font=self.F_NAV_BOLD if active else self.F_NAV,
            )
        self.page_title.configure(text=PAGES[key])
        self.page_sub.configure(text=PAGE_SUBS[key])
        getattr(self, f"page_{key}")()

    def _style_label(self, label, color=TEXT, font=None):
        label.configure(text_color=color, font=font or self.F_BODY)

    # -------------------------------------------------------- helpers ----
    def card(self, parent, title, sub=""):
        """Return (outer_frame, body_frame) for a titled panel."""
        box = ctk.CTkFrame(
            parent, fg_color=SURFACE, corner_radius=14, border_width=1, border_color=BORDER
        )
        head = ctk.CTkFrame(box, fg_color=SURFACE)
        head.pack(fill="x", padx=16, pady=(12, 2))
        ctk.CTkLabel(head, text=title, font=self.F_BODY_BOLD, text_color=TEXT).pack(side="left")
        if sub:
            ctk.CTkLabel(
                head, text=sub, font=self.F_SMALL, text_color=MUTED
            ).pack(side="right")
        body = ctk.CTkFrame(box, fg_color=SURFACE)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        return box, body

    def kpi(self, parent, label, value, sub="", accent=ACCENT):
        """One KPI tile: label, large value, caption."""
        box = ctk.CTkFrame(
            parent, fg_color=SURFACE2, corner_radius=12, border_width=1, border_color=BORDER
        )
        ctk.CTkLabel(box, text=label, font=self.F_SMALL, text_color=MUTED).pack(
            anchor="w", padx=14, pady=(12, 0)
        )
        ctk.CTkLabel(box, text=value, font=_font(24, "bold"), text_color=accent).pack(
            anchor="w", padx=14
        )
        if sub:
            ctk.CTkLabel(box, text=sub, font=self.F_SMALL, text_color=MUTED).pack(
                anchor="w", padx=14, pady=(2, 12)
            )
        return box

    def _empty_state(self, parent, title, text, button_text=None, command=None):
        box, body = self.card(parent, title, "Nothing to show yet")
        ctk.CTkLabel(
            body, text=text, font=self.F_BODY, text_color=MUTED, wraplength=760,
            justify="left",
        ).pack(anchor="w", pady=18)
        if button_text and command:
            ctk.CTkButton(
                body, text=button_text, command=command, height=34
            ).pack(anchor="w", pady=(6, 0))
        return box

    def _pct(self, value, digits=1):
        return "n/a" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{float(value) * 100:.{digits}f}%"

    def _num(self, value):
        return "n/a" if value is None else f"{int(value):,}"

    def _score_fn(self):
        """Cached scores for the active session (heavy for project mode)."""
        return self.session.ensure_scores()

    def _embed_chart(self, parent, fig):
        host = tk.Frame(parent, bg=SURFACE)
        host.pack(fill="both", expand=True)
        canvas = FigureCanvasTkAgg(fig, master=host)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(canvas, host, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill="x")

    def _draw_chart(self, parent, key, on_done=None, custom=None):
        """Build a figure in a worker thread and embed it when ready."""
        busy = ctk.CTkLabel(
            parent, text="drawing ...", font=self.F_SMALL, text_color=MUTED
        )
        busy.pack(pady=40)

        def work():
            try:
                is_custom = self.session.mode == "custom" if custom is None else custom
                if is_custom:
                    fig = gui_charts.build_custom(key, self.session)
                else:
                    fig = gui_charts.build(key, self._score_fn)
                err = None
            except Exception as exc:  # noqa: BLE001 - show, don't crash
                fig, err = None, exc
            self._post(self._chart_ready, parent, busy, fig, err, on_done)

        threading.Thread(target=work, daemon=True).start()

    def _chart_ready(self, parent, busy, fig, err, on_done):
        if not parent.winfo_exists():
            return
        busy.destroy()
        if err is not None:
            ctk.CTkLabel(
                parent, text=f"chart failed: {err}", font=self.F_SMALL,
                text_color=RED, wraplength=600, justify="left",
            ).pack(pady=24)
        else:
            self._embed_chart(parent, fig)
        if on_done:
            on_done()

    def _status(self, msg, color=MUTED):
        self.page_sub.configure(text=msg)
        self.status_pill.configure(text="Ready", text_color=color)

    def _update_source_card(self):
        if self.session._loaded:
            self.source_name.configure(text=self.session.name)
            self.source_meta.configure(
                text=f"{len(self.session.test):,} test flows · "
                f"threshold {self.session.threshold:.2f}"
            )
        else:
            self.source_name.configure(text="No data loaded")
            self.source_meta.configure(text="Run the pipeline or load your CSVs")

    def _reload_project(self):
        if self.session.mode == "custom":
            messagebox.showinfo(
                "Custom data active",
                "You are currently analyzing your own CSVs. Run the official "
                "pipeline on the My Data page or restart the app to return to "
                "the project results.",
            )
            return
        try:
            self.session.load_project()
            self._update_source_card()
            self._status("Project data reloaded")
            self.show_page(self.current)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Reload failed", str(exc))

    def _reload_data(self):
        if self.session.mode == "custom":
            messagebox.showinfo(
                "Custom data active",
                "Your custom run is active. Choose new files on My Data to replace it.",
            )
            return
        self._reload_project()

    # ---------------------------------------------------------- dashboard --
    def page_dashboard(self):
        wrap = ctk.CTkFrame(self.content, fg_color=BG)
        wrap.pack(fill="both", expand=True)
        if not self.session._loaded:
            self._empty_state(
                wrap,
                "No data loaded",
                "Run the pipeline to regenerate results/, or use My Data to "
                "train the five-model committee on your own train/test CSVs.",
                "Open My Data",
                lambda: self.show_page("mydata"),
            )
            return

        m = self.session.results
        t = self.session.tuning
        e = self.session.error
        thr = float(t.get("recommended_threshold", 0.55))
        ops = t.get("test_operating_points", {})
        op = ops.get(f"tuned_f1_{thr:.2f}") or m.get("Score Fusion (avg)", {})
        fus = m.get("Score Fusion (avg)", {})
        maj = m.get("Majority Voting (3/5)", {})

        box, body = self.card(
            wrap,
            "Network intrusion detection, explained",
            f"{self.session.name} · 5 models · 3/5 majority vote · score fusion · "
            f"validation-tuned threshold {thr:.2f}",
        )
        row = ctk.CTkFrame(body, fg_color=SURFACE)
        row.pack(fill="x")
        ctk.CTkLabel(
            row,
            text=(
                "Five classifiers are trained once on the official split. Their "
                "hard votes are combined 3-of-5, their continuous scores are "
                "averaged, and the mean reaches a threshold chosen on a "
                "validation split that never touches the test set. Explainability "
                "shows which flow features drive each verdict."
            ),
            font=self.F_BODY,
            text_color=TEXT,
            wraplength=940,
            justify="left",
        ).pack(side="left", padx=14, pady=14)
        btns = ctk.CTkFrame(row, fg_color=SURFACE)
        btns.pack(side="right", padx=14)
        ctk.CTkButton(
            btns, text="Run pipeline", height=34, command=lambda: self.show_page("pipeline")
        ).pack(fill="x", pady=3)
        ctk.CTkButton(
            btns, text="Use my own CSVs", height=34, fg_color=SURFACE2,
            hover_color="#22314c", command=lambda: self.show_page("mydata"),
        ).pack(fill="x", pady=3)

        kpis = ctk.CTkFrame(body, fg_color=SURFACE)
        kpis.pack(fill="x", pady=(12, 0))
        fp = op.get("FP", fus.get("FP", 0))
        tn = op.get("TN", fus.get("TN", 0))
        fpr = fp / (tn + fp) if (tn + fp) else 0
        items = [
            ("Score fusion F1", f"{op.get('f1', fus.get('f1', 0)) * 100:.1f}%", "tuned operating point"),
            ("Attack recall", f"{op.get('recall', fus.get('recall', 0)) * 100:.1f}%", f"{self._num(op.get('FN', fus.get('FN')))} attacks missed"),
            ("False alarms", self._num(fp), f"{fpr * 100:.1f}% of normal flows"),
            ("Voting recall", f"{maj.get('recall', 0) * 100:.1f}%", "3 of 5 models vote attack"),
        ]
        for i, (lab, val, sub) in enumerate(items):
            self.kpi(kpis, lab, val, sub).grid(
                row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0), pady=12
            )
            kpis.columnconfigure(i, weight=1)

        how = ctk.CTkFrame(wrap, fg_color=BG)
        how.pack(fill="x", pady=(12, 0))
        box, body = self.card(how, "How the detector works", "the supervisor's requirements")
        steps = [
            ("1 · Five models", "Logistic Regression, k-NN, Linear SVM, Decision Tree, Random Forest."),
            ("2 · Majority voting", "Each model votes attack/normal; ≥3 of 5 flags an attack."),
            ("3 · Score fusion", "The five attack scores are averaged into one confidence."),
            ("4 · Explainability", "RF importance, permutation importance and LR coefficients."),
        ]
        for i, (title, text) in enumerate(steps):
            tile = ctk.CTkFrame(body, fg_color=SURFACE2, corner_radius=10)
            tile.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            ctk.CTkLabel(tile, text=title, font=self.F_SMALL_BOLD, text_color=ACCENT).pack(
                anchor="w", padx=12, pady=(10, 2)
            )
            ctk.CTkLabel(
                tile, text=text, font=self.F_SMALL, text_color=TEXT, wraplength=260,
                justify="left",
            ).pack(anchor="w", padx=12, pady=(0, 12))
            body.columnconfigure(i, weight=1)

        grid = ctk.CTkFrame(wrap, fg_color=BG)
        grid.pack(fill="both", expand=True, pady=(12, 0))
        if self.session.mode == "custom":
            keys = [
                ("custom_metrics", "All approaches - my files"),
                ("custom_confusion", f"Confusion matrix - fusion @{self.session.threshold:.2f}"),
                ("custom_roc", "ROC curves - my files"),
                ("custom_threshold", "Threshold tuning - my files"),
                ("custom_families", "Missed attacks by family - my files"),
                ("custom_importance", "Random Forest importance - my files"),
            ]
        else:
            keys = [
                ("metrics_bars", "All approaches - test metrics"),
                ("confusion:Score Fusion (avg)", f"Confusion matrix - fusion @{thr:.2f}"),
                ("roc_curves", "ROC curves - all models + fusion"),
                ("threshold_curve", "Threshold tuning on validation"),
                ("error_by_family", "Missed attacks by family"),
                ("rf_importance", "Random Forest feature importance"),
            ]
        for i, (key, title) in enumerate(keys):
            box, body = self.card(grid, title)
            box.grid(
                row=i // 3, column=i % 3, sticky="nsew", padx=6, pady=6
            )
            grid.columnconfigure(i % 3, weight=1)
            grid.rowconfigure(i // 3, weight=1)
            self._draw_chart(body, key, custom=self.session.mode == "custom")

        bottom = ctk.CTkFrame(wrap, fg_color=BG)
        bottom.pack(fill="x", pady=(12, 0))
        bottom.columnconfigure(0, weight=3)
        bottom.columnconfigure(1, weight=2)
        box, body = self.card(bottom, "What the numbers say", "the security reading")
        box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ctk.CTkLabel(
            body,
            text=self._insights_text(op, fus, maj, e, thr),
            font=self.F_BODY,
            text_color=TEXT,
            wraplength=760,
            justify="left",
        ).pack(anchor="w", pady=10)

        box, body = self.card(bottom, "Explainability + metadata", "global views and the run environment")
        box.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        lines = self._explainability_lines()
        ctk.CTkLabel(
            body, text="\n".join(lines), font=self.F_SMALL, text_color=TEXT,
            wraplength=520, justify="left",
        ).pack(anchor="w", pady=10)

    def _insights_text(self, op, fus, maj, e, thr):
        fp = op.get("FP", fus.get("FP", 0))
        tn = op.get("TN", fus.get("TN", 0))
        fn = op.get("FN", fus.get("FN", 0))
        tp = op.get("TP", fus.get("TP", 0))
        fpr = fp / (tn + fp) if (tn + fp) else 0
        worst = e.get("worst_family", "unknown")
        worst_row = next((r for r in e.get("by_family", []) if r["family"] == worst), None)
        worst_text = ""
        if worst_row:
            worst_text = (
                f" The weakest family is {worst} "
                f"({worst_row['missed']:,} of {worst_row['attacks']:,} missed)."
            )
        ops = self.session.tuning.get("test_operating_points", {})
        safe_key = next((k for k in ops if k.startswith("safety_first_")), None)
        safe_text = ""
        if safe_key:
            s = ops[safe_key]
            safe_text = (
                f" Safety-first at {safe_key.split('_')[-1]} gives recall "
                f"{s['recall'] * 100:.1f}% at precision {s['precision'] * 100:.1f}%."
            )
        return (
            f"Fusion at {thr:.2f} catches {tp:,} of {tp + fn:,} attacks "
            f"(recall {op.get('recall', 0) * 100:.1f}%) and raises {fp:,} false "
            f"alarms on normal traffic ({fpr * 100:.1f}% FPR).{worst_text}"
            f" Majority voting catches {maj.get('recall', 0) * 100:.1f}% of attacks "
            f"but has no continuous score for ROC/PR. {safe_text}"
        )

    def _explainability_lines(self):
        lines = []
        tables = CUSTOM_TABLES if self.session.mode == "custom" else TABLES_DIR
        try:
            rf = pd.read_csv(tables / "rf_feature_importance.csv", index_col=0).iloc[:, 0]
            lines.append("Top RF features: " + ", ".join(str(i) for i in rf.head(5).index))
        except Exception:  # noqa: BLE001
            lines.append("Top RF features: run the pipeline to export importance tables.")
        try:
            lr = pd.read_csv(tables / "lr_coefficients.csv")
            top = lr.reindex(lr["coef"].abs().sort_values(ascending=False).index).head(5)
            lines.append("Top LR drivers: " + ", ".join(top["feature"].astype(str)))
        except Exception:  # noqa: BLE001
            lines.append("Top LR drivers: run the pipeline to export coefficient tables.")
        meta = {}
        meta_path = (CUSTOM_METRICS if self.session.mode == "custom" else METRICS_DIR) / "run_metadata.json"
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:  # noqa: BLE001
            meta = {}
        lines.append(
            f"{meta.get('train_rows', '?'):,} train / {meta.get('test_rows', '?'):,} test rows"
            if isinstance(meta.get("train_rows"), int)
            else "Run metadata: not available yet"
        )
        lines.append(f"Encoded features: {meta.get('encoded_feature_count', '?')}")
        ci = self.session.tuning.get("bootstrap_ci_95", {})
        if ci.get("f1"):
            lines.append(
                f"Fusion F1 95% CI: {ci['f1'][0] * 100:.1f}-{ci['f1'][1] * 100:.1f}%"
            )
        lines.append(f"Threshold: {self.session.threshold:.2f}")
        return lines

    # -------------------------------------------------------- analyze flow --
    def page_analyze(self):
        wrap = ctk.CTkFrame(self.content, fg_color=BG)
        wrap.pack(fill="both", expand=True)
        if not self.session._loaded:
            self._empty_state(
                wrap,
                "No detector loaded",
                "Run the pipeline or load your own CSVs before analyzing flows.",
                "Open My Data",
                lambda: self.show_page("mydata"),
            )
            return
        wrap.columnconfigure(0, weight=1)
        wrap.columnconfigure(1, weight=2)
        wrap.rowconfigure(0, weight=1)

        left = ctk.CTkFrame(wrap, fg_color=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = ctk.CTkFrame(wrap, fg_color=BG)
        right.grid(row=0, column=1, sticky="nsew")

        box, body = self.card(left, "Detector", "current data source")
        self.det_status = ctk.CTkLabel(
            body,
            text=(
                f"{len(self.session.models)} models · threshold "
                f"{self.session.threshold:.2f} · {len(self.session.test):,} test flows"
            ),
            font=self.F_SMALL,
            text_color=GREEN,
            wraplength=440,
            justify="left",
        )
        self.det_status.pack(anchor="w", pady=6)
        ctk.CTkButton(
            body, text="Reload data", height=32, command=self._reload_data
        ).pack(anchor="w", pady=(6, 0))

        box, body = self.card(left, "Pick a test flow", "real rows from the active test set")
        btns = ctk.CTkFrame(body, fg_color=SURFACE)
        btns.pack(fill="x", pady=4)
        for text, kind in [
            ("Random attack", "attack"),
            ("Random normal", "normal"),
            ("Surprise me", "any"),
        ]:
            ctk.CTkButton(
                btns, text=text, height=34, width=130,
                command=lambda k=kind: self._pick(k),
            ).pack(side="left", padx=4)
        row = ctk.CTkFrame(body, fg_color=SURFACE)
        row.pack(fill="x", pady=(8, 0))
        ctk.CTkLabel(row, text="row #", font=self.F_BODY_BOLD, text_color=TEXT).pack(side="left")
        self.row_var = tk.StringVar()
        ctk.CTkEntry(
            row, textvariable=self.row_var, width=10, font=self.F_BODY,
            fg_color=SURFACE2, border_color=BORDER, text_color=TEXT,
        ).pack(side="left", padx=8)
        ctk.CTkButton(row, text="Go", width=70, command=self._pick_index).pack(side="left")

        box, body = self.card(left, "Flow features", "raw CSV fields")
        self.flow_grid = ctk.CTkScrollableFrame(
            body, fg_color=SURFACE2, corner_radius=10, height=380
        )
        self.flow_grid.pack(fill="both", expand=True)
        ctk.CTkLabel(
            self.flow_grid,
            text="Pick a flow to inspect its features.",
            font=self.F_BODY,
            text_color=MUTED,
        ).pack(anchor="w", pady=12)

        box, body = self.card(right, "Committee verdict", "5 models · 3/5 majority · mean score vs tuned threshold")
        self.verdict = ctk.CTkLabel(
            body, text="-", font=_font(30, "bold"), text_color=MUTED
        )
        self.verdict.pack(pady=(8, 2))
        self.vote_line = ctk.CTkLabel(
            body, text="", font=self.F_BODY, text_color=TEXT
        )
        self.vote_line.pack()
        self.model_frame = ctk.CTkFrame(body, fg_color=SURFACE)
        self.model_frame.pack(fill="x", pady=10)
        self.model_rows = []
        for name in self.session.models.keys():
            row = ctk.CTkFrame(self.model_frame, fg_color=SURFACE2, corner_radius=10)
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(
                row, text=name, font=self.F_SMALL_BOLD, text_color=TEXT, width=165, anchor="w"
            ).pack(side="left", padx=10)
            prog = ctk.CTkProgressBar(
                row, width=260, height=12, corner_radius=6,
                progress_color=ACCENT, fg_color=BORDER,
            )
            prog.pack(side="left", padx=10, pady=12)
            vote = ctk.CTkLabel(
                row, text="", font=self.F_SMALL_BOLD, text_color=MUTED, width=105, anchor="w"
            )
            vote.pack(side="left", padx=10)
            self.model_rows.append({"name": name, "prog": prog, "vote": vote})

        self.gauge = tk.Canvas(body, bg=SURFACE, height=46, highlightthickness=0)
        self.gauge.pack(fill="x", pady=(8, 0))
        self.gauge_text = ctk.CTkLabel(
            body, text="", font=self.F_BODY, text_color=MUTED
        )
        self.gauge_text.pack()

        box, body = self.card(right, "Ground truth check", "decide first, then check - like a SOC queue")
        self.truth_btn = ctk.CTkButton(
            body, text="Reveal ground truth", height=36, state="disabled",
            command=self._reveal_truth,
        )
        self.truth_btn.pack(anchor="w", pady=4)
        self.truth_label = ctk.CTkLabel(
            body, text="No flow selected yet.", font=self.F_BODY, text_color=MUTED,
            wraplength=620, justify="left",
        )
        self.truth_label.pack(anchor="w")

        box, body = self.card(right, "Why this flow", "permutation contribution to the fused score")
        self.explain_btn = ctk.CTkButton(
            body, text="Explain this flow", height=36, command=self._explain_current
        )
        self.explain_btn.pack(anchor="w", pady=4)
        self.explain_status = ctk.CTkLabel(
            body, text="Pick a flow, then ask why.", font=self.F_SMALL, text_color=MUTED,
            wraplength=620, justify="left",
        )
        self.explain_status.pack(anchor="w")
        self.explain_frame = ctk.CTkFrame(body, fg_color=SURFACE)
        self.explain_frame.pack(fill="both", expand=True, pady=(8, 0))

    def _pick(self, kind):
        if not self.session._loaded:
            return
        pos = self.session.pick_index(kind, self.rng)
        self._show_flow(pos)

    def _pick_index(self):
        if not self.session._loaded:
            return
        try:
            pos = int(self.row_var.get().strip())
        except ValueError:
            self.det_status.configure(text="enter a row number", text_color=RED)
            return
        if not 0 <= pos < len(self.session.test):
            self.det_status.configure(
                text=f"row must be 0-{len(self.session.test) - 1}", text_color=RED
            )
            return
        self._show_flow(pos)

    def _show_flow(self, pos):
        r = self.session.classify(pos)
        self._last = (pos, r)
        self._explain_token += 1
        token = self._explain_token
        for child in self.flow_grid.winfo_children():
            child.destroy()
        row = self.session.test.iloc[pos]
        for i, col in enumerate(FLOW_FIELDS):
            if col not in row.index:
                continue
            ctk.CTkLabel(
                self.flow_grid, text=col, font=self.F_MONO, text_color=MUTED
            ).grid(row=i, column=0, sticky="w", padx=10, pady=4)
            ctk.CTkLabel(
                self.flow_grid, text=str(row[col]), font=self.F_MONO_BOLD, text_color=TEXT
            ).grid(row=i, column=1, sticky="w", padx=10, pady=4)

        is_attack = r["decision"] == "ATTACK"
        self.verdict.configure(
            text=r["decision"], text_color=RED if is_attack else GREEN
        )
        self.vote_line.configure(
            text=(
                f"majority {r['n_votes']}/5 models voted attack   |   "
                f"fused score {r['fused']:.3f}   |   fusion says {r['fusion_decision']}"
            )
        )
        for item, (name, score, vote) in zip(
            self.model_rows, zip(r["scores"].keys(), r["scores"].values(), r["votes"])
        ):
            item["prog"].set(float(score))
            item["prog"].configure(
                progress_color=RED if vote else GREEN
            )
            item["vote"].configure(
                text="ATTACK" if vote else "normal",
                text_color=RED if vote else GREEN,
            )
        self._gauge_score = r["fused"]
        self._gauge_thr = self.session.threshold
        self._draw_gauge()
        self.truth_btn.configure(state="normal")
        self.truth_label.configure(
            text="Decide first, then check - like a real SOC queue.",
            text_color=MUTED,
        )
        self._explain_current(pos, token)

    def _draw_gauge(self):
        g = self.gauge
        g.delete("all")
        w = max(g.winfo_width(), 400)
        score, thr = self._gauge_score, self._gauge_thr
        g.create_rectangle(0, 10, w, 34, fill="#0a0f18", outline=BORDER)
        g.create_rectangle(
            0, 10, int(w * min(max(score, 0.0), 1.0)), 34,
            fill=RED if score >= thr else GREEN, outline="",
        )
        tx = int(w * min(max(thr, 0.0), 1.0))
        g.create_line(tx, 2, tx, 42, fill=ACCENT, width=2)
        g.create_text(
            tx + 6, 12, text=f"threshold {thr:.2f}", fill=ACCENT,
            font=(FONT, 10), anchor="w",
        )
        self.gauge_text.configure(
            text=(
                f"fused score {score:.3f} - "
                f"{'above' if score >= thr else 'below'} threshold {thr:.2f}"
            ),
            text_color=TEXT if score >= thr else MUTED,
        )

    def _reveal_truth(self):
        if not self._last:
            return
        pos, r = self._last
        truth = "attack" if r["truth"] == 1 else "normal"
        correct = r["decision"].lower() == truth
        self.truth_label.configure(
            text=(
                f"ground truth: {truth} ({r['family']})   ->   "
                f"committee was {'correct' if correct else 'WRONG - failure case'}"
            ),
            text_color=GREEN if correct else RED,
        )

    def _explain_current(self, pos=None, token=None):
        if pos is None:
            if not self._last:
                return
            pos = self._last[0]
        if token is None:
            token = self._explain_token
        self.explain_btn.configure(state="disabled")
        self.explain_status.configure(text="Computing permutation contributions ...", text_color=AMBER)

        def work():
            try:
                feats = self.session.explain_flow(pos, n_repeats=3, background=32)
                self._post(self._show_explain, feats, token)
            except Exception as exc:  # noqa: BLE001
                self._post(self._show_explain_error, str(exc), token)

        threading.Thread(target=work, daemon=True).start()

    def _show_explain(self, feats, token):
        if token != self._explain_token or self.current != "analyze":
            return
        if not self.explain_btn.winfo_exists():
            return
        self.explain_btn.configure(state="normal")
        for child in self.explain_frame.winfo_children():
            child.destroy()
        if not feats:
            self.explain_status.configure(
                text="No feature contributions available.", text_color=MUTED
            )
            return
        top = max(f["drop"] for f in feats) or 1.0
        ctk.CTkLabel(
            self.explain_frame,
            text=f"baseline fused score {feats[0]['baseline']:.3f}",
            font=self.F_SMALL, text_color=MUTED,
        ).pack(anchor="w", pady=(0, 4))
        for f in feats[:8]:
            row = ctk.CTkFrame(self.explain_frame, fg_color=SURFACE2, corner_radius=8)
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(
                row, text=f["feature"], font=self.F_SMALL, text_color=TEXT, width=220,
                anchor="w",
            ).pack(side="left", padx=8)
            prog = ctk.CTkProgressBar(
                row, width=240, height=10, corner_radius=5,
                progress_color=ACCENT2, fg_color=BORDER,
            )
            prog.pack(side="left", padx=8, pady=12)
            prog.set(min(f["drop"] / top, 1.0))
            ctk.CTkLabel(
                row, text=f"-{f['drop']:.3f}", font=self.F_SMALL_BOLD,
                text_color=AMBER, width=80, anchor="w",
            ).pack(side="left", padx=8)
        self.explain_status.configure(
            text="Top contributions to the fused score (drop when the feature is shuffled).",
            text_color=GREEN,
        )

    def _show_explain_error(self, msg, token):
        if token != self._explain_token or self.current != "analyze":
            return
        if not self.explain_btn.winfo_exists():
            return
        self.explain_btn.configure(state="normal")
        self.explain_status.configure(text=f"explanation failed: {msg}", text_color=RED)

    # ------------------------------------------------------------- my data --
    def page_mydata(self):
        wrap = ctk.CTkFrame(self.content, fg_color=BG)
        wrap.pack(fill="both", expand=True)
        box, body = self.card(
            wrap,
            "Run the five-model detector on your own CSVs",
            "train/test files with a 'label' column (0/1); attack_cat is optional",
        )
        self.train_path = None
        self.test_path = None

        def file_row(label, attr, is_train):
            row = ctk.CTkFrame(body, fg_color=SURFACE2, corner_radius=10)
            row.pack(fill="x", pady=4)
            ctk.CTkLabel(
                row, text=label, font=self.F_BODY_BOLD, text_color=TEXT, width=140, anchor="w"
            ).pack(side="left", padx=12)
            lbl = ctk.CTkLabel(
                row, text="No file chosen", font=self.F_SMALL, text_color=MUTED,
                anchor="w",
            )
            lbl.pack(side="left", padx=10, expand=True, fill="x")

            def choose():
                try:
                    path = filedialog.askopenfilename(
                        title="Choose " + label,
                        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                    )
                    if not path:
                        return
                    if is_train:
                        self.train_path = path
                        lbl.configure(text=Path(path).name, text_color=TEXT)
                    else:
                        self.test_path = path
                        lbl.configure(text=Path(path).name, text_color=TEXT)
                except Exception as exc:  # noqa: BLE001
                    messagebox.showerror("File dialog error", str(exc))

            ctk.CTkButton(row, text="Choose CSV", width=130, height=32, command=choose).pack(
                side="right", padx=12
            )
            return lbl

        self.train_label = file_row("Training CSV", "train", True)
        self.test_label = file_row("Test CSV", "test", False)
        ctk.CTkLabel(
            body,
            text="Both files must contain both classes and the same feature columns. "
            "The 50k-row k-NN practicality cap and the leakage-safe preprocessing "
            "are applied automatically.",
            font=self.F_SMALL,
            text_color=MUTED,
            wraplength=900,
            justify="left",
        ).pack(anchor="w", pady=(8, 4))

        self.train_btn = ctk.CTkButton(
            body, text="Train 5 models on my files", font=self.F_BODY_BOLD, height=42,
            command=self._start_custom,
        )
        self.train_btn.pack(fill="x", pady=10)
        self.progress = ctk.CTkProgressBar(body, height=12, corner_radius=6)
        self.progress.pack(fill="x")
        self.progress.set(0)
        self.status_label = ctk.CTkLabel(
            body, text="Idle", font=self.F_SMALL, text_color=MUTED
        )
        self.status_label.pack(anchor="w", pady=(4, 0))
        self.log = ctk.CTkTextbox(
            body, height=150, font=self.F_MONO, fg_color="#0a0f18", text_color="#9fb3c8",
            border_width=0,
        )
        self.log.pack(fill="x", pady=8)
        self.summary = ctk.CTkFrame(body, fg_color=SURFACE)
        self.summary.pack(fill="x", pady=(8, 0))

    def _log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _start_custom(self):
        if not self.train_path or not self.test_path:
            messagebox.showwarning("Missing files", "Choose both a training and a test CSV.")
            return
        self.train_btn.configure(state="disabled")
        self.progress.set(0)
        self.status_label.configure(text="Starting ...", text_color=ACCENT)
        self._log(f"\n$ training on {Path(self.train_path).name} -> {Path(self.test_path).name}")
        self._q = queue.Queue()
        self._busy = True

        def worker():
            def prog(key, label, detail):
                self._q.put(("prog", key, label, detail))

            try:
                self.session.run_custom(
                    self.train_path, self.test_path, progress=prog
                )
                self._q.put(("done", None))
            except Exception as exc:  # noqa: BLE001
                import traceback
                tb = traceback.format_exc()
                self._q.put(("error", f"{exc}\n\n{tb}"))

        threading.Thread(target=worker, daemon=True).start()
        self._poll_custom()

    def _poll_custom(self):
        try:
            while True:
                msg = self._q.get_nowait()
                if msg[0] == "prog":
                    _, key, label, detail = msg
                    self.status_label.configure(
                        text=f"{label} - {detail}", text_color=ACCENT
                    )
                    self.progress.set(_STAGE_FRACTION.get(key, 0.1))
                elif msg[0] == "done":
                    self._finish_custom()
                    return
                elif msg[0] == "error":
                    self._fail_custom(msg[1])
                    return
        except queue.Empty:
            pass
        if self._busy:
            self.after(120, self._poll_custom)

    def _finish_custom(self):
        self._busy = False
        self.train_btn.configure(state="normal")
        self.progress.set(1)
        self.status_label.configure(text="Custom run complete", text_color=GREEN)
        self._log("Done - metrics, tables and importances saved under results/user_run/")
        self._update_source_card()
        for child in self.summary.winfo_children():
            child.destroy()
        m = self.session.results.get("Score Fusion (avg)", {})
        op = (
            self.session.tuning.get("test_operating_points", {}).get(
                f"tuned_f1_{self.session.threshold:.2f}", m
            )
        )
        items = [
            ("Training rows", self._num(len(self.session.train))),
            ("Test flows", self._num(len(self.session.test))),
            ("Fusion F1", f"{op.get('f1', 0) * 100:.1f}%"),
            ("Attack recall", f"{op.get('recall', 0) * 100:.1f}%"),
            ("False alarms", self._num(op.get("FP", 0))),
            ("Threshold", f"{self.session.threshold:.2f}"),
        ]
        kpis_box = ctk.CTkFrame(self.summary, fg_color=SURFACE)
        kpis_box.pack(fill="x")
        for i, (lab, val) in enumerate(items):
            self.kpi(kpis_box, lab, val).grid(
                row=i // 3, column=i % 3, sticky="nsew", padx=6, pady=6
            )
        actions = ctk.CTkFrame(self.summary, fg_color=SURFACE)
        actions.pack(fill="x", padx=12, pady=(0, 12))
        ctk.CTkButton(
            actions, text="Analyze a flow", command=lambda: self.show_page("analyze")
        ).pack(side="left", padx=6)
        ctk.CTkButton(
            actions, text="Open charts", command=lambda: self.show_page("charts")
        ).pack(side="left", padx=6)
        ctk.CTkButton(
            actions, text="Open custom results", fg_color=SURFACE2,
            hover_color="#22314c", command=lambda: self._open_path(CUSTOM_ROOT),
        ).pack(side="left", padx=6)
        self._status(
            f"Custom data loaded: {self.session.name} · {len(self.session.test):,} test flows"
        )

    def _fail_custom(self, msg):
        self._busy = False
        self.train_btn.configure(state="normal")
        self.status_label.configure(text="Run failed", text_color=RED)
        self._log(f"ERROR: {msg}")
        messagebox.showerror("Custom run failed", msg)

    def _open_path(self, path):
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not open path", str(exc))

    # ------------------------------------------------------------- charts --
    def page_charts(self):
        wrap = ctk.CTkFrame(self.content, fg_color=BG)
        wrap.pack(fill="both", expand=True)
        if not self.session._loaded:
            self._empty_state(
                wrap,
                "No data loaded",
                "Load the project results or train on your own CSVs first.",
                "Open My Data",
                lambda: self.show_page("mydata"),
            )
            return

        box, body = self.card(
            wrap,
            "Chart source",
            "every figure is generated live from the active dataset",
        )
        ctk.CTkLabel(
            body,
            text=(
                f"{self.session.name} · {len(self.session.test):,} test flows · "
                f"fusion threshold {self.session.threshold:.2f}"
            ),
            font=self.F_BODY,
            text_color=TEXT,
        ).pack(anchor="w", pady=4)
        row = ctk.CTkFrame(body, fg_color=SURFACE)
        row.pack(fill="x", pady=6)
        ctk.CTkButton(
            row, text="Use my own CSVs", command=lambda: self.show_page("mydata")
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            row, text="Reload project", command=self._reload_project
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            row, text="Refresh", fg_color=SURFACE2, hover_color="#22314c",
            command=self._refresh_current_chart,
        ).pack(side="left", padx=4)

        body_row = ctk.CTkFrame(wrap, fg_color=BG)
        body_row.pack(fill="both", expand=True, pady=(12, 0))
        body_row.columnconfigure(1, weight=1)
        body_row.rowconfigure(0, weight=1)

        left = ctk.CTkFrame(body_row, fg_color=BG, width=340)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        ctk.CTkLabel(left, text="Charts", font=self.F_H1, text_color=TEXT).pack(anchor="w")
        self.chart_list = ctk.CTkScrollableFrame(
            left, fg_color=SURFACE, corner_radius=12, height=600
        )
        self.chart_list.pack(fill="both", expand=True, pady=(6, 0))
        self.chart_buttons = {}
        choices = (
            gui_charts.custom_chart_choices()
            if self.session.mode == "custom"
            else gui_charts.chart_choices()
        )
        self.chart_keys = [k for k, _ in choices]
        for key, label in choices:
            btn = ctk.CTkButton(
                self.chart_list,
                text=label,
                fg_color="transparent",
                hover_color=SURFACE2,
                text_color=MUTED,
                font=self.F_SMALL,
                anchor="w",
                height=38,
                corner_radius=8,
                border_width=0,
                command=lambda k=key: self._select_chart(k),
            )
            btn.pack(fill="x", padx=6, pady=2)
            self.chart_buttons[key] = btn

        right = ctk.CTkFrame(body_row, fg_color=BG)
        right.grid(row=0, column=1, sticky="nsew")
        self.preview_title = ctk.CTkLabel(
            right, text="Select a chart", font=self.F_H1, text_color=TEXT, anchor="w"
        )
        self.preview_title.pack(anchor="w")
        self.preview_status = ctk.CTkLabel(
            right,
            text="Generated live from the active dataset - no saved PNGs.",
            font=self.F_SMALL,
            text_color=MUTED,
            anchor="w",
        )
        self.preview_status.pack(anchor="w", pady=(2, 8))
        self.preview = ctk.CTkFrame(
            right, fg_color=SURFACE, corner_radius=12, border_width=1, border_color=BORDER
        )
        self.preview.pack(fill="both", expand=True)
        ctk.CTkLabel(
            self.preview,
            text="Pick a chart on the left.",
            font=self.F_BODY,
            text_color=MUTED,
        ).pack(pady=50)
        if self.chart_keys:
            self._select_chart(self.chart_keys[0])

    def _select_chart(self, key):
        self._current_chart = key
        label = dict(gui_charts.custom_chart_choices() if self.session.mode == "custom"
                     else gui_charts.chart_choices()).get(key, key)
        self.preview_title.configure(text=label)
        for k, btn in self.chart_buttons.items():
            btn.configure(
                fg_color=SURFACE2 if k == key else "transparent",
                text_color=ACCENT if k == key else MUTED,
            )
        self.preview_status.configure(text="Generating ...", text_color=AMBER)
        for child in self.preview.winfo_children():
            child.destroy()
        self._chart_token += 1
        self._generate_chart(self._chart_token)

    def _generate_chart(self, token=None):
        if not self._current_chart:
            return
        token = self._chart_token if token is None else token
        key = self._current_chart

        def work():
            try:
                if self.session.mode == "custom":
                    fig = gui_charts.build_custom(key, self.session)
                else:
                    fig = gui_charts.build(key, self._score_fn)
                self._post(self._embed_preview, fig, token)
            except Exception as exc:  # noqa: BLE001
                self._post(self._preview_error, str(exc), token)

        threading.Thread(target=work, daemon=True).start()

    def _embed_preview(self, fig, token):
        if token != self._chart_token or self.current != "charts":
            return
        if not self.preview.winfo_exists():
            return
        for child in self.preview.winfo_children():
            child.destroy()
        self._embed_chart(self.preview, fig)
        self.preview_status.configure(
            text="Generated live from the active dataset - no saved PNGs.",
            text_color=GREEN,
        )

    def _preview_error(self, msg, token=None):
        if token is not None and token != self._chart_token:
            return
        self.preview_status.configure(text=f"chart failed: {msg}", text_color=RED)

    def _refresh_current_chart(self):
        if self._current_chart:
            self._select_chart(self._current_chart)

    # ------------------------------------------------------------- tables --
    def page_tables(self):
        wrap = ctk.CTkFrame(self.content, fg_color=BG)
        wrap.pack(fill="both", expand=True)
        if not self.session._loaded:
            self._empty_state(
                wrap,
                "No data loaded",
                "Run the pipeline or load your own CSVs before browsing tables.",
                "Open My Data",
                lambda: self.show_page("mydata"),
            )
            return

        box, body = self.card(
            wrap,
            "Metric tables and JSON",
            "every CSV in results/tables/ and results/metrics/, plus the custom run",
        )
        self.search_var = tk.StringVar()
        entry = ctk.CTkEntry(
            body,
            textvariable=self.search_var,
            placeholder_text="filter tables ...",
            font=self.F_BODY,
            fg_color=SURFACE2,
            border_color=BORDER,
            text_color=TEXT,
        )
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<KeyRelease>", lambda _e: self._refresh_tables(self.search_var.get()))
        ctk.CTkButton(
            body, text="Refresh", command=self._refresh_tables
        ).pack(side="left", padx=6)
        ctk.CTkButton(
            body, text="Open file", fg_color=SURFACE2, hover_color="#22314c",
            command=self._open_selected_table,
        ).pack(side="left", padx=6)
        self.table_status = ctk.CTkLabel(
            body, text="", font=self.F_SMALL, text_color=MUTED
        )
        self.table_status.pack(side="left", padx=10)

        body_row = ctk.CTkFrame(wrap, fg_color=BG)
        body_row.pack(fill="both", expand=True, pady=(12, 0))
        body_row.columnconfigure(1, weight=1)
        body_row.rowconfigure(0, weight=1)

        left = ctk.CTkFrame(body_row, fg_color=BG, width=340)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        ctk.CTkLabel(left, text="Files", font=self.F_H1, text_color=TEXT).pack(anchor="w")
        self.table_list = ctk.CTkScrollableFrame(
            left, fg_color=SURFACE, corner_radius=12, height=600
        )
        self.table_list.pack(fill="both", expand=True, pady=(6, 0))

        right = ctk.CTkFrame(body_row, fg_color=BG)
        right.grid(row=0, column=1, sticky="nsew")
        self.table_head = ctk.CTkLabel(
            right, text="No table loaded", font=self.F_H1, text_color=TEXT, anchor="w"
        )
        self.table_head.pack(anchor="w")
        self.table_host = ctk.CTkFrame(right, fg_color=SURFACE, corner_radius=12,
                                      border_width=1, border_color=BORDER)
        self.table_host.pack(fill="both", expand=True, pady=(8, 0))
        self._table_token += 1
        self._refresh_tables()
        preferred = next(
            (name for name in ("metrics_summary.csv", "error_by_family.csv")
             if name in self._table_map),
            next(iter(self._table_map), None),
        )
        if preferred:
            self.after(80, lambda name=preferred: self._load_table(name))

    def _refresh_tables(self, filt=None):
        if filt is None:
            filt = getattr(self, "search_var", tk.StringVar()).get().lower()
        for child in self.table_list.winfo_children():
            child.destroy()
        self._table_map = {}
        self._table_buttons = {}
        paths = []
        paths.extend(sorted(TABLES_DIR.glob("*.csv")))
        paths.extend(sorted(METRICS_DIR.glob("*.json")))
        if self.session.mode == "custom":
            paths.extend(sorted(CUSTOM_TABLES.glob("*.csv")))
            paths.extend(sorted(CUSTOM_METRICS.glob("*.json")))
        seen = set()
        for p in paths:
            if p.name in seen:
                continue
            seen.add(p.name)
            if filt and filt not in p.name.lower():
                continue
            btn = ctk.CTkButton(
                self.table_list,
                text=p.name,
                fg_color="transparent",
                hover_color=SURFACE2,
                text_color=MUTED,
                font=self.F_SMALL,
                anchor="w",
                height=34,
                corner_radius=8,
                border_width=0,
                command=lambda n=p.name: self._load_table(n),
            )
            btn.pack(fill="x", padx=6, pady=2)
            self._table_map[p.name] = p
            self._table_buttons[p.name] = btn
        if not self._table_map:
            ctk.CTkLabel(
                self.table_list, text="No matching files", font=self.F_SMALL,
                text_color=MUTED,
            ).pack(padx=12, pady=20)
        self.table_status.configure(text=f"{len(self._table_map)} files")

    def _load_table(self, name, token=None):
        path = self._table_map.get(name)
        if path is None:
            return
        token = self._table_token if token is None else token
        self._table_name = name
        self.table_status.configure(text="loading ...", text_color=ACCENT)

        def work():
            try:
                rows, cols, is_json, raw = self._read_table(path)
                err = None
            except Exception as exc:  # noqa: BLE001
                rows, cols, is_json, raw, err = None, None, False, None, exc
            self._post(self._show_table, name, rows, cols, is_json, raw, err, token)

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _read_table(path):
        """Return (rows, cols, is_json, raw_json) for a CSV or JSON result."""
        if path.suffix == ".csv":
            df = pd.read_csv(path).fillna("")
            return df.values.tolist(), list(df.columns), False, None
        data = json.loads(Path(path).read_text())
        if isinstance(data, list) and data and isinstance(data[0], dict):
            cols = list(dict.fromkeys(k for r in data for k in r))
            rows = [[App._cell(r.get(c)) for c in cols] for r in data]
            return rows, cols, False, None
        if isinstance(data, dict):
            dicts = {k: v for k, v in data.items() if isinstance(v, dict)}
            if dicts:
                cols = list(dict.fromkeys(k for v in dicts.values() for k in v))
                rows = [[name] + [App._cell(v.get(c)) for c in cols]
                        for name, v in dicts.items()]
                return rows, ["approach"] + cols, False, None
            return None, None, True, json.dumps(data, indent=2)
        return None, None, True, json.dumps(data, indent=2)

    @staticmethod
    def _cell(value):
        if isinstance(value, float):
            text = f"{value:.4f}".rstrip("0").rstrip(".")
            return text + ".0" if "." not in text else text
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return f"[{len(value)} records]"
        if isinstance(value, (dict, list)):
            text = json.dumps(value)
            return text if len(text) <= 60 else text[:57] + "..."
        return "" if value is None else str(value)

    def _show_table(self, name, rows, cols, is_json, raw, err, token):
        if token != self._table_token or self.current != "tables":
            return
        for child in self.table_host.winfo_children():
            child.destroy()
        if err is not None:
            ctk.CTkLabel(
                self.table_host, text=f"failed: {err}", font=self.F_SMALL,
                text_color=RED, wraplength=900, justify="left",
            ).pack(padx=20, pady=20, anchor="w")
            self.table_head.configure(text=name)
            self.table_status.configure(text="failed", text_color=RED)
            return
        if is_json:
            text = ctk.CTkTextbox(
                self.table_host, font=self.F_MONO, fg_color=SURFACE2, text_color=TEXT,
                border_width=0, wrap="word",
            )
            text.pack(fill="both", expand=True, padx=12, pady=12)
            text.insert("1.0", raw or "")
            text.configure(state="disabled")
            self.table_head.configure(text=name)
            self.table_status.configure(text="JSON document", text_color=MUTED)
            return
        self._table_rows = rows
        self._table_cols = cols
        self._table_sort = None
        self._table_desc = False
        self.table_head.configure(text=f"{name} ({len(rows):,} rows)")
        self._populate_table()

    def _populate_table(self):
        for child in self.table_host.winfo_children():
            child.destroy()
        filt = self.search_var.get().lower().strip() if hasattr(self, "search_var") else ""
        rows = self._table_rows
        if filt:
            rows = [
                r for r in rows
                if any(filt in str(v).lower() for v in r)
            ]
        if self._table_sort is not None and self._table_sort < len(self._table_cols):
            idx = self._table_sort
            rows = sorted(
                rows,
                key=lambda r: r[idx] if idx < len(r) else "",
                reverse=self._table_desc,
            )
        shown = rows[:MAX_TABLE_ROWS]
        frame = ctk.CTkFrame(self.table_host, fg_color=SURFACE)
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        tv = ttk.Treeview(frame, columns=self._table_cols, show="headings",
                          selectmode="extended")
        for i, c in enumerate(self._table_cols):
            tv.heading(
                c,
                text=str(c),
                command=lambda ci=i: self._sort_table(ci),
            )
            maxlen = max([len(str(c))] + [len(str(r[i])) if i < len(r) else 0 for r in self._table_rows[:500]])
            width = min(360, max(110, maxlen * 7))
            tv.column(c, width=width, anchor="center", stretch=True)
        for i, row in enumerate(shown):
            tv.insert("", "end", values=row, tags=("even" if i % 2 == 0 else "odd",))
        tv.tag_configure("even", background=SURFACE)
        tv.tag_configure("odd", background=SURFACE2)
        tv.grid(row=0, column=0, sticky="nsew")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=tv.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tv.xview)
        tv.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.table_status.configure(
            text=f"showing {len(shown):,} of {len(self._table_rows):,} rows",
            text_color=MUTED,
        )

    def _sort_table(self, index):
        if self._table_sort == index:
            self._table_desc = not self._table_desc
        else:
            self._table_sort = index
            self._table_desc = False
        self._populate_table()

    def _open_selected_table(self):
        name = self._table_name or next(iter(self._table_map), None)
        if name is None:
            return
        path = self._table_map[name]
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not open file", str(exc))

    # -------------------------------------------------------- error analysis --
    def page_errors(self):
        wrap = ctk.CTkFrame(self.content, fg_color=BG)
        wrap.pack(fill="both", expand=True)
        if not self.session._loaded:
            self._empty_state(
                wrap,
                "No error analysis available",
                "Run the pipeline or load your own CSVs to build the error breakdown.",
                "Open My Data",
                lambda: self.show_page("mydata"),
            )
            return
        e = self.session.error
        t = self.session.tuning
        if not e:
            self._empty_state(
                wrap,
                "No error analysis available",
                "The error analysis is missing. Run the pipeline or a custom run.",
            )
            return

        thr = self.session.threshold
        ops = t.get("test_operating_points", {})
        op = ops.get(f"tuned_f1_{thr:.2f}") or self.session.results.get("Score Fusion (avg)", {})
        fp = op.get("FP", 0)
        tn = op.get("TN", 0)
        fpr = fp / (tn + fp) if (tn + fp) else 0

        kpis = ctk.CTkFrame(wrap, fg_color=BG)
        kpis.pack(fill="x")
        items = [
            ("Attacks missed", self._num(e.get("missed_attacks")), "fusion at tuned threshold"),
            ("False alarms", self._num(e.get("false_alarms")), f"{fpr * 100:.1f}% of normal flows"),
            ("Voting misses", self._num(e.get("majority_missed_attacks")), "3/5 committee"),
            ("Fusion F1", f"{op.get('f1', 0) * 100:.1f}%", "tuned operating point"),
        ]
        for i, (lab, val, sub) in enumerate(items):
            self.kpi(kpis, lab, val, sub).grid(
                row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0), pady=8
            )
            kpis.columnconfigure(i, weight=1)

        body_row = ctk.CTkFrame(wrap, fg_color=BG)
        body_row.pack(fill="both", expand=True, pady=(8, 0))
        body_row.columnconfigure(0, weight=3)
        body_row.columnconfigure(1, weight=2)
        body_row.rowconfigure(0, weight=1)

        left = ctk.CTkFrame(body_row, fg_color=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = ctk.CTkFrame(body_row, fg_color=BG)
        right.grid(row=0, column=1, sticky="nsew")

        box, body = self.card(left, "Missed attacks by family", "fusion detector, official/custom test set")
        cols = ("family", "test_support", "attacks", "missed", "family_recall")
        tv = ttk.Treeview(body, columns=cols, show="headings", height=9)
        for c, h, w in [
            ("family", "Family", 150),
            ("test_support", "Test rows", 100),
            ("attacks", "Attacks", 100),
            ("missed", "Missed", 90),
            ("family_recall", "Recall", 100),
        ]:
            tv.heading(c, text=h)
            tv.column(c, width=w, anchor="w" if c == "family" else "center")
        for f in sorted(e.get("by_family", []), key=lambda r: r["missed"], reverse=True):
            rec = f.get("family_recall")
            tv.insert(
                "", "end",
                values=(
                    f["family"],
                    self._num(f["test_support"]),
                    self._num(f["attacks"]),
                    self._num(f["missed"]),
                    f"{rec * 100:.1f}%" if rec is not None else "-",
                ),
                tags=("miss",) if f["missed"] > 0 else (),
            )
        tv.tag_configure("miss", background="#3a2230")
        tv.pack(fill="both", expand=True)
        self._draw_chart(body, "custom_families" if self.session.mode == "custom" else "error_by_family")

        box2, body2 = self.card(left, "Committee agreement", "errors per vote count")
        cols2 = ("votes", "records", "missed_attacks", "false_alarms")
        tv2 = ttk.Treeview(body2, columns=cols2, show="headings", height=7)
        for c, h, w in [
            ("votes", "Models voting attack", 180),
            ("records", "Records", 110),
            ("missed_attacks", "Missed attacks", 150),
            ("false_alarms", "False alarms", 130),
        ]:
            tv2.heading(c, text=h)
            tv2.column(c, width=w, anchor="w" if c == "votes" else "center")
        for b in e.get("vote_bands", []):
            tv2.insert(
                "", "end",
                values=(
                    f"{b['votes']}/5",
                    self._num(b["records"]),
                    self._num(b["missed_attacks"]),
                    self._num(b["false_alarms"]),
                ),
            )
        tv2.pack(fill="x")
        self._draw_chart(
            body2,
            "custom_vote_bands" if self.session.mode == "custom" else "vote_bands",
        )

        box3, body3 = self.card(right, "Operating points", "thresholds applied once to the test set")
        cols3 = ("point", "threshold", "precision", "recall", "f1", "FP", "FN")
        tv3 = ttk.Treeview(body3, columns=cols3, show="headings", height=7)
        for c, h, w in [
            ("point", "Point", 170),
            ("threshold", "Threshold", 100),
            ("precision", "Precision", 100),
            ("recall", "Recall", 90),
            ("f1", "F1", 90),
            ("FP", "False alarms", 110),
            ("FN", "Missed attacks", 130),
        ]:
            tv3.heading(c, text=h)
            tv3.column(c, width=w, anchor="w" if c == "point" else "center")
        labels = {
            "default_0.50": "Default 0.50",
        }
        for key, val in ops.items():
            label = labels.get(key, key)
            if key.startswith("tuned_f1_"):
                label = f"Tuned F1 ({key.split('_')[-1]})"
            elif key.startswith("safety_first_"):
                label = f"Safety-first ({key.split('_')[-1]})"
            tv3.insert(
                "", "end",
                values=(
                    label,
                    f"{float(key.split('_')[-1]):.2f}" if "_" in key else "0.50",
                    f"{val.get('precision', 0) * 100:.1f}%",
                    f"{val.get('recall', 0) * 100:.1f}%",
                    f"{val.get('f1', 0) * 100:.1f}%",
                    self._num(val.get("FP")),
                    self._num(val.get("FN")),
                ),
            )
        tv3.pack(fill="x")

        box4, body4 = self.card(right, "Confidence intervals", "bootstrap 95% CI at the tuned point")
        ci = t.get("bootstrap_ci_95", {})
        if ci.get("f1"):
            lines = [
                f"F1: {ci['f1'][0] * 100:.1f}% - {ci['f1'][1] * 100:.1f}%",
                f"Recall: {ci['recall'][0] * 100:.1f}% - {ci['recall'][1] * 100:.1f}%",
                f"Precision: {ci['precision'][0] * 100:.1f}% - {ci['precision'][1] * 100:.1f}%",
                f"ROC-AUC: {ci['roc_auc'][0]:.3f} - {ci['roc_auc'][1]:.3f}",
            ]
        else:
            lines = ["Bootstrap intervals are not available for this run."]
        ctk.CTkLabel(
            body4, text="\n".join(lines), font=self.F_BODY, text_color=TEXT,
            wraplength=520, justify="left",
        ).pack(anchor="w", pady=8)

        box5, body5 = self.card(right, "Analyst read", "what the numbers mean and what to do")
        ctk.CTkLabel(
            body5, text=self._error_text(e, t, op, fpr), font=self.F_BODY, text_color=TEXT,
            wraplength=560, justify="left",
        ).pack(anchor="w", pady=8)

    def _error_text(self, e, t, op, fpr):
        by_family = sorted(e.get("by_family", []), key=lambda r: r["missed"], reverse=True)
        worst = by_family[0] if by_family else {}
        rare = [
            r for r in by_family
            if r.get("attacks") and r["attacks"] < 1000
        ]
        rare_text = ""
        if rare:
            rare_text = " Rare families: " + ", ".join(
                f"{r['family']} ({r['missed']}/{r['attacks']})" for r in rare[:4]
            ) + "."
        ops = t.get("test_operating_points", {})
        safe_key = next((k for k in ops if k.startswith("safety_first_")), None)
        safe_text = ""
        if safe_key:
            s = ops[safe_key]
            safe_text = (
                f" The safety-first point ({safe_key.split('_')[-1]}) gives "
                f"recall {s['recall'] * 100:.1f}% at precision "
                f"{s['precision'] * 100:.1f}%."
            )
        recs = []
        if worst.get("missed", 0) > 0:
            recs.append(
                f"Prioritize a second look at {worst['family']}: "
                f"{worst['missed']} attacks missed."
            )
        if fpr > 0.20:
            recs.append("The false-alarm rate is high; consider the safety-first trade-off before deployment.")
        if not recs:
            recs.append("The detector is behaving well on this test set; keep monitoring drift.")
        return (
            f"Fusion misses {e.get('missed_attacks', 0):,} attacks and raises "
            f"{e.get('false_alarms', 0):,} false alarms at the tuned threshold "
            f"({fpr * 100:.1f}% FPR).{rare_text}{safe_text} "
            + " ".join(recs)
        )

    # -------------------------------------------------------- explainability --
    def page_explain(self):
        wrap = ctk.CTkFrame(self.content, fg_color=BG)
        wrap.pack(fill="both", expand=True)
        if not self.session._loaded:
            self._empty_state(
                wrap,
                "No model loaded",
                "Train or load the committee before computing explanations.",
                "Open My Data",
                lambda: self.show_page("mydata"),
            )
            return

        m = self.session.results
        fus = m.get("Score Fusion (avg)", {})
        kpis = ctk.CTkFrame(wrap, fg_color=BG)
        kpis.pack(fill="x")
        items = [
            ("Encoded features", f"{len(self.session.feat_names):,}"),
            ("Top RF feature", self._top_feature_name("rf_feature_importance.csv")),
            ("Top permutation feature", self._top_feature_name("permutation_importance.csv")),
            ("Top LR attack driver", self._top_lr_driver()),
        ]
        for i, (lab, val) in enumerate(items):
            self.kpi(kpis, lab, str(val)).grid(
                row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0), pady=8
            )
            kpis.columnconfigure(i, weight=1)

        grid = ctk.CTkFrame(wrap, fg_color=BG)
        grid.pack(fill="x", pady=(12, 0))
        if self.session.mode == "custom":
            keys = [
                ("custom_importance", "Random Forest importance - my files"),
                ("custom_perm_importance", "Permutation importance - my files"),
                ("custom_lr_coef", "Logistic regression coefficients - my files"),
            ]
        else:
            keys = [
                ("rf_importance", "Random Forest importance (Gini)"),
                ("perm_importance", "Permutation importance"),
                ("lr_coef", "Logistic regression coefficients"),
            ]
        for i, (key, title) in enumerate(keys):
            box, body = self.card(grid, title)
            box.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            grid.columnconfigure(i, weight=1)
            self._draw_chart(body, key, custom=self.session.mode == "custom")

        box, body = self.card(
            wrap,
            "Explain one flow",
            "permutation contribution to the fused score, averaged over the five models",
        )
        row = ctk.CTkFrame(body, fg_color=SURFACE)
        row.pack(fill="x", pady=4)
        for text, kind in [
            ("Random attack", "attack"),
            ("Random normal", "normal"),
            ("Surprise me", "any"),
        ]:
            ctk.CTkButton(
                row, text=text, height=34, width=140,
                command=lambda k=kind: self._explain_pick(k),
            ).pack(side="left", padx=4)
        ctk.CTkLabel(row, text="row #", font=self.F_BODY_BOLD, text_color=TEXT).pack(side="left", padx=(16, 4))
        self.explain_row_var = tk.StringVar()
        ctk.CTkEntry(
            row, textvariable=self.explain_row_var, width=10, font=self.F_BODY,
            fg_color=SURFACE2, border_color=BORDER, text_color=TEXT,
        ).pack(side="left")
        ctk.CTkButton(row, text="Go", width=70, command=self._explain_index).pack(side="left")
        self.explain_status = ctk.CTkLabel(
            body, text="Pick a flow, then compute its contributions.", font=self.F_SMALL,
            text_color=MUTED, wraplength=900, justify="left",
        )
        self.explain_status.pack(anchor="w", pady=(6, 0))
        self.explain_frame = ctk.CTkScrollableFrame(
            body, fg_color=SURFACE2, corner_radius=10, height=260
        )
        self.explain_frame.pack(fill="both", expand=True, pady=(8, 0))

    def _top_feature_name(self, filename):
        tables = CUSTOM_TABLES if self.session.mode == "custom" else TABLES_DIR
        try:
            df = pd.read_csv(tables / filename, index_col=0)
            return str(df.iloc[0, 0]).replace("num__", "").replace("cat__", "")
        except Exception:  # noqa: BLE001
            return "n/a"

    def _top_lr_driver(self):
        tables = CUSTOM_TABLES if self.session.mode == "custom" else TABLES_DIR
        try:
            df = pd.read_csv(tables / "lr_coefficients.csv")
            top = df.reindex(df["coef"].abs().sort_values(ascending=False).index).iloc[0]
            return str(top["feature"]).replace("num__", "").replace("cat__", "")
        except Exception:  # noqa: BLE001
            return "n/a"

    def _explain_pick(self, kind):
        if not self.session._loaded:
            return
        self._explain_flow(self.session.pick_index(kind, self.rng))

    def _explain_index(self):
        if not self.session._loaded:
            return
        try:
            pos = int(self.explain_row_var.get().strip())
        except ValueError:
            self.explain_status.configure(text="enter a row number", text_color=RED)
            return
        if not 0 <= pos < len(self.session.test):
            self.explain_status.configure(
                text=f"row must be 0-{len(self.session.test) - 1}", text_color=RED
            )
            return
        self._explain_flow(pos)

    def _explain_flow(self, pos):
        self._explain_token += 1
        token = self._explain_token
        self.explain_status.configure(
            text="Computing permutation contributions ...", text_color=AMBER
        )

        def work():
            try:
                feats = self.session.explain_flow(pos, n_repeats=3, background=32)
                self._post(self._show_explain_page, feats, pos, token)
            except Exception as exc:  # noqa: BLE001
                self._post(self._show_explain_page_error, str(exc), token)

        threading.Thread(target=work, daemon=True).start()

    def _show_explain_page(self, feats, pos, token):
        if token != self._explain_token or self.current != "explain":
            return
        if not self.explain_frame.winfo_exists():
            return
        for child in self.explain_frame.winfo_children():
            child.destroy()
        if not feats:
            self.explain_status.configure(
                text="No feature contributions available.", text_color=MUTED
            )
            return
        row = self.session.test.iloc[pos]
        truth = "attack" if int(row[TARGET]) == 1 else "normal"
        ctk.CTkLabel(
            self.explain_frame,
            text=(
                f"row {pos} · true label: {truth} ({row.get('attack_cat', 'Unknown')}) · "
                f"top contributions to the fused score"
            ),
            font=self.F_SMALL_BOLD,
            text_color=TEXT,
            wraplength=900,
            justify="left",
        ).pack(anchor="w", pady=(0, 6))
        top = max(f["drop"] for f in feats) or 1.0
        for f in feats[:12]:
            r = ctk.CTkFrame(self.explain_frame, fg_color=SURFACE2, corner_radius=8)
            r.pack(fill="x", pady=2)
            ctk.CTkLabel(
                r, text=f["feature"], font=self.F_SMALL, text_color=TEXT, width=260,
                anchor="w",
            ).pack(side="left", padx=8)
            prog = ctk.CTkProgressBar(
                r, width=320, height=10, corner_radius=5,
                progress_color=ACCENT2, fg_color=BORDER,
            )
            prog.pack(side="left", padx=8, pady=12)
            prog.set(min(f["drop"] / top, 1.0))
            ctk.CTkLabel(
                r, text=f"-{f['drop']:.3f}", font=self.F_SMALL_BOLD,
                text_color=AMBER, width=90, anchor="w",
            ).pack(side="left", padx=8)
        self.explain_status.configure(
            text="Each bar is the drop in the fused score when that feature is shuffled.",
            text_color=GREEN,
        )

    def _show_explain_page_error(self, msg, token):
        if token != self._explain_token or self.current != "explain":
            return
        if not self.explain_frame.winfo_exists():
            return
        self.explain_status.configure(text=f"explanation failed: {msg}", text_color=RED)

    # -------------------------------------------------------- run pipeline --
    def page_pipeline(self):
        wrap = ctk.CTkFrame(self.content, fg_color=BG)
        wrap.pack(fill="both", expand=True)
        box, body = self.card(
            wrap,
            "Run the experiment in the app",
            "pipeline.py runs in a worker thread; progress, stages and logs appear here",
        )
        self.include_mc = ctk.CTkCheckBox(
            body,
            text="Include the 10-class multiclass extension (slow)",
            font=self.F_BODY,
            text_color=TEXT,
            fg_color=SURFACE2,
            hover_color=SURFACE,
            border_color=BORDER,
            checkmark_color=ACCENT,
        )
        self.include_mc.pack(anchor="w", pady=(0, 8))
        btn_row = ctk.CTkFrame(body, fg_color="transparent")
        btn_row.pack(fill="x")
        self.run_btn = ctk.CTkButton(
            btn_row, text="Run pipeline", font=self.F_BODY_BOLD, height=42,
            command=self._start_pipeline,
        )
        self.run_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.open_results_btn = ctk.CTkButton(
            btn_row, text="Open results folder", font=self.F_BODY, height=42,
            fg_color=SURFACE2, hover_color="#22314c",
            command=lambda: self._open_path(RESULTS),
        )
        self.open_results_btn.pack(side="right", padx=(6, 0))
        self.progress = ctk.CTkProgressBar(body, height=12, corner_radius=6)
        self.progress.pack(fill="x", pady=(10, 2))
        self.progress.set(0)
        self.pipeline_status = ctk.CTkLabel(
            body, text="Idle", font=self.F_SMALL, text_color=MUTED
        )
        self.pipeline_status.pack(anchor="w")
        self.pipeline_log = ctk.CTkTextbox(
            body, height=220, font=self.F_MONO, fg_color="#0a0f18", text_color="#9fb3c8",
            border_width=0,
        )
        self.pipeline_log.pack(fill="x", pady=8)

        stages = ctk.CTkFrame(body, fg_color=SURFACE2, corner_radius=10)
        stages.pack(fill="x", pady=(8, 0))
        self.stage_labels = {}
        for i, (key, label) in enumerate(STAGES):
            row = ctk.CTkFrame(stages, fg_color=SURFACE2)
            row.pack(fill="x", pady=1)
            ctk.CTkLabel(row, text=label, font=self.F_SMALL, text_color=MUTED, width=340,
                         anchor="w").pack(side="left", padx=10)
            status = ctk.CTkLabel(
                row, text="pending", font=self.F_SMALL_BOLD, text_color=MUTED, anchor="e"
            )
            status.pack(side="right", padx=10)
            self.stage_labels[key] = status

        self.pipeline_summary = ctk.CTkFrame(wrap, fg_color=BG)
        self.pipeline_summary.pack(fill="x", pady=(12, 0))

    def _append_pipeline_log(self, text):
        if not self.pipeline_log.winfo_exists():
            return
        self.pipeline_log.configure(state="normal")
        self.pipeline_log.insert("end", text + "\n")
        self.pipeline_log.see("end")
        self.pipeline_log.configure(state="disabled")

    def _start_pipeline(self):
        if self._busy:
            return
        self._busy = True
        self.run_btn.configure(state="disabled")
        self.progress.set(0)
        self.pipeline_status.configure(text="Starting ...", text_color=ACCENT)
        for key, status in self.stage_labels.items():
            status.configure(text="pending", text_color=MUTED)
        self._append_pipeline_log("\n=== pipeline run ===")
        self._q = queue.Queue()

        class _QueueWriter:
            def __init__(self, q):
                self.q = q

            def write(self, s):
                if s:
                    self.q.put(("log", s))

            def flush(self):
                pass

        def worker():
            def prog(key, label, detail):
                self._q.put(("prog", key, label, detail))

            try:
                with contextlib.redirect_stdout(_QueueWriter(self._q)):
                    pipeline.main(
                        progress=prog,
                        include_multiclass=bool(self.include_mc.get()),
                    )
                self._q.put(("done", None))
            except Exception as exc:  # noqa: BLE001
                import traceback
                tb = traceback.format_exc()
                self._q.put(("error", f"{exc}\n\n{tb}"))

        threading.Thread(target=worker, daemon=True).start()
        self._poll_pipeline()

    def _poll_pipeline(self):
        try:
            while True:
                msg = self._q.get_nowait()
                if msg[0] == "log":
                    self._append_pipeline_log(msg[1].rstrip())
                elif msg[0] == "prog":
                    _, key, label, detail = msg
                    self.pipeline_status.configure(
                        text=f"{label} - {detail}", text_color=ACCENT
                    )
                    self.progress.set(_STAGE_FRACTION.get(key, 0.05))
                    if key in self.stage_labels:
                        self.stage_labels[key].configure(text="running", text_color=AMBER)
                elif msg[0] == "done":
                    self._finish_pipeline()
                    return
                elif msg[0] == "error":
                    self._fail_pipeline(msg[1])
                    return
        except queue.Empty:
            pass
        except Exception:  # noqa: BLE001 - keep the poller alive
            pass
        finally:
            if self._busy:
                self.after(120, self._poll_pipeline)

    def _finish_pipeline(self):
        self._busy = False
        self.run_btn.configure(state="normal")
        self.progress.set(1)
        self.pipeline_status.configure(text="Complete", text_color=GREEN)
        self._append_pipeline_log("=== complete ===")
        for key, status in self.stage_labels.items():
            status.configure(text="done", text_color=GREEN)
        try:
            self.session.load_project()
            self._update_source_card()
        except Exception:  # noqa: BLE001
            pass
        for child in self.pipeline_summary.winfo_children():
            child.destroy()
        m = self.session.results.get("Score Fusion (avg)", {})
        t = self.session.tuning
        thr = t.get("recommended_threshold", 0.55)
        op = t.get("test_operating_points", {}).get(f"tuned_f1_{thr:.2f}", m)
        ctk.CTkLabel(
            self.pipeline_summary,
            text="Run complete - headline results",
            font=self.F_H1,
            text_color=TEXT,
        ).pack(anchor="w", pady=(0, 6))
        kpis = ctk.CTkFrame(self.pipeline_summary, fg_color=BG)
        kpis.pack(fill="x")
        for i, (lab, val, sub) in enumerate(
            [
                ("Fusion F1", f"{op.get('f1', 0) * 100:.1f}%", f"threshold {thr:.2f}"),
                ("Recall", f"{op.get('recall', 0) * 100:.1f}%", "attacks caught"),
                ("Precision", f"{op.get('precision', 0) * 100:.1f}%", "alerts that are real"),
                ("False alarms", self._num(op.get("FP", 0)), "normal flagged attack"),
            ]
        ):
            self.kpi(kpis, lab, val, sub).grid(
                row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0)
            )
            kpis.columnconfigure(i, weight=1)
        actions = ctk.CTkFrame(self.pipeline_summary, fg_color=BG)
        actions.pack(fill="x", pady=8)
        ctk.CTkButton(
            actions, text="Open dashboard", command=lambda: self.show_page("dashboard")
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            actions, text="Open results folder", fg_color=SURFACE2,
            hover_color="#22314c", command=lambda: self._open_path(RESULTS),
        ).pack(side="left", padx=4)
        self._status("Pipeline complete - results refreshed")

    def _fail_pipeline(self, msg):
        self._busy = False
        self.run_btn.configure(state="normal")
        self.pipeline_status.configure(text="Failed", text_color=RED)
        self._append_pipeline_log(f"ERROR: {msg}")
        messagebox.showerror("Pipeline failed", msg)


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()