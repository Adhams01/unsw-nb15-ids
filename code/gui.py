"""UNSW-NB15 IDS desktop console built with Qt.

Run ``python src/gui.py`` or double-click ``launch_gui.bat``.

The application has no About page and no raw tkinter interface.  Dashboard,
flow analysis, charts, tables, error analysis, explainability and pipeline
controls all operate on the same active :class:`gui_session.Session`.
"""

import contextlib
import json
import os
import queue
import sys
import threading
import traceback
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gui_charts
import pipeline
from config import (
    CUSTOM_ROOT,
    RESULTS,
    SEED,
    TARGET,
    TEST_CSV,
    TRAIN_CSV,
)
from gui_session import FUSION_NAME, MAJORITY_NAME, Session
from gui_widgets import (
    ACCENT,
    ACCENT_2,
    AMBER,
    APP_STYLESHEET,
    BORDER,
    GREEN,
    MUTED,
    PANEL_ALT,
    RED,
    TEXT,
    ChartView,
    DataTable,
    ScoreGauge,
    TableCell,
    badge,
    button,
    card,
    font,
    kpi,
    label,
    nav_button,
    progress,
)

PAGES = [
    ("dashboard", "Dashboard"),
    ("analyze", "Analyze Flow"),
    ("mydata", "My CSVs"),
    ("charts", "Charts"),
    ("tables", "Tables"),
    ("errors", "Error Analysis"),
    ("explain", "Explainability"),
    ("pipeline", "Run Pipeline"),
]
PAGE_SUBS = {
    "dashboard": "A focused view of the five-model committee and its security trade-offs",
    "analyze": "Inspect one flow, both committee decisions and the features behind them",
    "mydata": "Train the same five models on your own train/test CSV files",
    "charts": "Generate figures on demand from the active CSV run — never from saved PNGs",
    "tables": "Search, sort and inspect metrics and rows from the active run",
    "errors": "Find missed attacks, false alarms and the flows that need analyst review",
    "explain": "Global feature evidence and local explanations for individual flows",
    "pipeline": "Run the official experiment with a visual stage tracker",
}
STAGES = [
    ("load", "Load data"),
    ("prep", "Preprocess (train-only fit)"),
    ("train", "Train and evaluate five models"),
    ("ensembles", "Majority voting + score fusion"),
    ("explain", "Explainability"),
    ("tune", "Threshold tuning on validation"),
    ("error", "Error analysis"),
    ("multiclass", "Optional multiclass extension"),
    ("save", "Save committee and artefacts"),
    ("charts", "Export figures and tables"),
    ("done", "Complete"),
]
STAGE_FRACTION = {
    key: index / max(len(STAGES) - 1, 1) for index, (key, _) in enumerate(STAGES)
}
MAX_TABLE_ROWS = 500
CHART_DESCRIPTIONS = {
    "metrics": "Compare the five classifiers with majority voting and tuned score fusion.",
    "class_distribution": "Check the normal/attack balance in the active train and test data.",
    "threshold": "The threshold is selected on validation data, not on the test set.",
    "confusion:fusion": "Raw TN, FP, FN and TP counts at the active fusion threshold.",
    "roc": "Ranking quality for each of the five models and the fused score.",
    "pr": "Precision–recall trade-off with the actual selected operating point.",
    "family_errors": "Which attack families contribute the most missed detections.",
    "vote_bands": "Errors grouped by how many of the five models voted attack.",
    "rf_importance": "Random Forest feature importance from the active fitted model.",
    "permutation_importance": "Held-out permutation importance computed for the active model.",
    "lr_coefficients": "Signed logistic-regression drivers for attack and normal predictions.",
}


def _clear_layout(layout):
    """Remove all widgets and nested layouts from a Qt layout."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        child_layout = item.layout()
        if widget is not None:
            widget.deleteLater()
        elif child_layout is not None:
            _clear_layout(child_layout)


class App(QMainWindow):
    """Main Qt window with sidebar navigation and one scrollable page at a time."""

    def __init__(self, auto_boot=True):
        """Build the window and optionally load the official project in a worker."""
        super().__init__()
        self.session = Session()
        self.rng = np.random.RandomState(SEED)
        self.current = "dashboard"
        self._ui_q = queue.Queue()
        self._busy = False
        self._job_token = 0
        self._page_token = 0
        self._chart_token = 0
        self._table_token = 0
        self._flow_explain_token = 0
        self._explain_page_token = 0
        self._error_examples_token = 0
        self._session_generation = 0
        self._last_flow = None
        self._explain_selected_position = None
        self._page_widgets = {}
        self._page_generations = {}
        self._building_page = None
        self.train_path = ""
        self.test_path = ""
        self._pipeline_log_lines = []
        self._custom_log_lines = []
        self._custom_state = {
            "status": "Idle — choose both files when you are ready.",
            "color": MUTED,
            "progress": 0,
            "running": False,
            "summary": None,
            "log_visible": True,
        }
        self._pipeline_state = {
            "status": "Idle — the official dataset and saved committee are used when available.",
            "color": MUTED,
            "progress": 0,
            "running": False,
            "summary": None,
            "stages": {key: "Pending" for key, _title in STAGES},
            "include_mc": False,
            "log_visible": True,
        }
        self._table_map = {}
        self._table_path = None
        self._current_chart_key = None
        self._build_window()
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_ui)
        self._poll_timer.start(80)
        if auto_boot:
            QTimer.singleShot(100, self._boot)

    # ---------------------------------------------------------- chrome ---
    def _build_window(self):
        """Create the sidebar, header and scrollable page host."""
        self.setWindowTitle("UNSW-NB15 IDS — Five-model console")
        self.resize(1440, 900)
        self.setMinimumSize(1180, 760)
        self.setStyleSheet(APP_STYLESHEET)
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        sidebar = QFrame(central)
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(238)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(16, 22, 16, 16)
        side_layout.setSpacing(5)
        side_layout.addWidget(label("IDS / CONSOLE", 22, ACCENT, True))
        side_layout.addWidget(label("UNSW-NB15", 15, TEXT, True))
        side_layout.addWidget(label("Five models · two fusion rules", 10, MUTED, wrap=True))
        side_layout.addSpacing(18)
        side_layout.addWidget(label("WORKSPACE", 9, MUTED, True))
        self.nav_buttons = {}
        for key, title in PAGES:
            nav = nav_button(title, lambda checked=False, k=key: self.show_page(k), sidebar)
            side_layout.addWidget(nav)
            self.nav_buttons[key] = nav
        side_layout.addStretch(1)

        source_card = QFrame(sidebar)
        source_card.setObjectName("Inset")
        source_layout = QVBoxLayout(source_card)
        source_layout.setContentsMargins(12, 10, 12, 10)
        source_layout.addWidget(label("ACTIVE DATA SOURCE", 9, MUTED, True))
        self.source_name = label("Loading…", 11, TEXT, True, wrap=True)
        self.source_meta = label("", 9, MUTED, wrap=True)
        source_layout.addWidget(self.source_name)
        source_layout.addWidget(self.source_meta)
        side_layout.addWidget(source_card)
        side_layout.addWidget(button("Run pipeline", lambda: self.show_page("pipeline"), secondary=True, parent=sidebar))
        side_layout.addWidget(button("Use my CSVs", lambda: self.show_page("mydata"), secondary=True, parent=sidebar))

        main = QWidget(central)
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(24, 18, 24, 18)
        main_layout.setSpacing(10)
        header = QWidget(main)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        title_layout = QVBoxLayout()
        title_layout.setSpacing(2)
        self.page_title = label("", 22, TEXT, True)
        self.page_sub = label("", 11, MUTED, wrap=True)
        title_layout.addWidget(self.page_title)
        title_layout.addWidget(self.page_sub)
        header_layout.addLayout(title_layout, 1)
        self.back_dashboard_button = button("← Dashboard", lambda: self.show_page("dashboard"), secondary=True)
        self.back_dashboard_button.setToolTip("Return to the Dashboard")
        header_layout.addWidget(self.back_dashboard_button, 0, Qt.AlignTop)
        self.back_dashboard_button.hide()
        self.status_pill = badge("Ready", GREEN)
        self.status_pill.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(self.status_pill, 0, Qt.AlignTop)
        main_layout.addWidget(header)

        self.scroll = QScrollArea(main)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.page_host = QWidget()
        self.page_layout = QVBoxLayout(self.page_host)
        self.page_layout.setContentsMargins(0, 0, 0, 0)
        self.page_layout.setSpacing(12)
        self.scroll.setWidget(self.page_host)
        main_layout.addWidget(self.scroll, 1)
        root.addWidget(sidebar)
        root.addWidget(main, 1)

    def _page_wrap(self):
        """Create and retain a page container for navigation and background work."""
        key = self._building_page or self.current
        wrap = QWidget()
        wrap.setObjectName(f"Page_{key}")
        layout = QVBoxLayout(wrap)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.page_layout.addWidget(wrap)
        self._page_widgets[key] = wrap
        self._page_generations[key] = self._session_generation
        wrap.hide()
        return wrap, layout

    def _invalidate_page_callbacks(self):
        """Invalidate page-local workers without cancelling pipeline/CSV jobs."""
        self._page_token += 1
        self._chart_token += 1
        self._table_token += 1
        self._flow_explain_token += 1
        self._explain_page_token += 1
        self._error_examples_token += 1

    def _session_changed(self):
        """Invalidate stale page workers and refresh the visible data page.

        CSV and pipeline pages render from retained state instead of being
        destroyed, so a background run can finish while another page is open.
        """
        self._session_generation += 1
        self._invalidate_page_callbacks()
        self._last_flow = None
        self._explain_selected_position = None
        if self.current == "mydata" and hasattr(self, "custom_status"):
            self._render_custom_state()
            self._page_generations[self.current] = self._session_generation
        elif self.current == "pipeline" and hasattr(self, "pipeline_status"):
            self._render_pipeline_state()
            self._page_generations[self.current] = self._session_generation
        else:
            self.show_page(self.current, force=True)

    def show_page(self, key, force=False):
        """Switch pages without destroying their widgets or run results."""
        if key not in dict(PAGES):
            return
        cached = self._page_widgets.get(key)
        generation_changed = cached is not None and self._page_generations.get(key) != self._session_generation
        needs_build = force or cached is None or generation_changed
        if needs_build:
            if force or generation_changed:
                self._invalidate_page_callbacks()
            if cached is not None:
                self.page_layout.removeWidget(cached)
                cached.deleteLater()
                self._page_widgets.pop(key, None)
                self._page_generations.pop(key, None)
            self._building_page = key
            try:
                getattr(self, f"page_{key}")()
            finally:
                self._building_page = None
        self.current = key
        for page_key, widget in self._page_widgets.items():
            widget.setVisible(page_key == key)
        cached = self._page_widgets.get(key)
        if cached is not None:
            cached.show()
        for name, nav in self.nav_buttons.items():
            nav.setChecked(name == key)
        self.page_title.setText(dict(PAGES)[key])
        self.page_sub.setText(PAGE_SUBS[key])
        self.back_dashboard_button.setVisible(key != "dashboard")
        self.scroll.verticalScrollBar().setValue(0)
        if key == "mydata" and hasattr(self, "custom_status"):
            self._render_custom_state()
        elif key == "pipeline" and hasattr(self, "pipeline_status"):
            self._render_pipeline_state()

    # ------------------------------------------------------- thread pump --
    def _post(self, callback, *args):
        """Post a UI callback from a worker thread."""
        self._ui_q.put((callback, args))

    def _poll_ui(self):
        """Apply worker callbacks on Qt's UI thread."""
        try:
            while True:
                callback, args = self._ui_q.get_nowait()
                try:
                    callback(*args)
                except Exception as exc:  # noqa: BLE001 - keep the UI alive
                    traceback.print_exc()
                    self._log_crash(getattr(callback, "__name__", str(callback)), exc)
        except queue.Empty:
            pass

    def _log_crash(self, where, exc):
        """Write a local diagnostic without exposing it in the UI."""
        try:
            path = RESULTS / "gui_errors.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(f"\n=== {where} ===\n{exc}\n")
        except OSError:
            pass

    def _status(self, text, color=MUTED):
        """Update the small status pill."""
        self.status_pill.setText(text)
        self.status_pill.setStyleSheet(
            f"background: {PANEL_ALT}; border: 1px solid {BORDER}; "
            f"border-radius: 6px; padding: 5px 9px; color: {color}; font-weight: 600;"
        )

    # ------------------------------------------------------------ boot ---
    def _boot(self):
        """Load the official committee without blocking the window."""
        if self._busy:
            return
        self._busy = True
        self._job_token += 1
        token = self._job_token
        boot_session = Session()
        self._status("Loading…", AMBER)

        def work():
            """Load the boot/demo session off the UI thread and report the outcome."""
            try:
                boot_session.load_project()
                self._post(self._boot_done, token, boot_session)
            except Exception as exc:  # noqa: BLE001
                self._post(self._boot_failed, token, str(exc))

        threading.Thread(target=work, daemon=True).start()
        self.show_page("dashboard")

    def _boot_done(self, token, boot_session):
        """Finish official project loading if no newer job replaced it."""
        if token != self._job_token:
            return
        self._busy = False
        self.session = boot_session
        self._update_source_card()
        self._status("Ready", GREEN)
        self._session_changed()

    def _boot_failed(self, token, message):
        """Show a useful empty state when official artefacts are absent."""
        if token != self._job_token:
            return
        self._busy = False
        self._update_source_card()
        self._status("Official data unavailable", RED)
        if self.current == "dashboard":
            self.show_page("dashboard")
        self.page_sub.setText(f"Official data unavailable: {message}")

    def _update_source_card(self):
        """Refresh the sidebar's active source label."""
        if self.session._loaded:
            self.source_name.setText(self.session.name)
            self.source_meta.setText(
                f"{len(self.session.test):,} test flows · threshold {self.session.threshold:.2f}"
            )
        else:
            self.source_name.setText("No data loaded")
            self.source_meta.setText("Run the pipeline or choose your CSVs")

    def _load_official(self):
        """Switch back to the official project from a background worker."""
        if self._busy:
            return
        self._busy = True
        self._job_token += 1
        token = self._job_token
        self._status("Loading official data…", AMBER)

        def work():
            """Load the official UNSW-NB15 session off the UI thread and report the outcome."""
            try:
                official_session = Session()
                official_session.load_project()
                self._post(self._official_loaded, token, official_session)
            except Exception as exc:  # noqa: BLE001
                self._post(self._official_failed, token, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _official_loaded(self, token, official_session=None):
        """Finish switching to official data after a complete load."""
        if token != self._job_token:
            return
        if official_session is not None:
            self.session = official_session
        self._busy = False
        self._update_source_card()
        self._status("Official data ready", GREEN)
        self._session_changed()
        self.show_page("dashboard")

    def _official_failed(self, token, message):
        """Report an official-data loading failure."""
        if token != self._job_token:
            return
        self._busy = False
        self._status("Load failed", RED)
        QMessageBox.warning(self, "Could not load official data", message)

    # ---------------------------------------------------------- helpers --
    def _page_empty(self, layout, title, text, primary_text=None, primary_command=None):
        """Add a consistent empty state with an actionable button."""
        frame, body = card(layout.parentWidget(), title, "Nothing to show yet")
        body.addWidget(label(text, 12, MUTED, wrap=True))
        if primary_text and primary_command:
            body.addWidget(button(primary_text, primary_command, primary=True))
        layout.addWidget(frame)
        return frame

    def _kpi_grid(self, items, columns=4, parent=None):
        """Create a responsive grid of headline metric tiles."""
        host = parent or QWidget()
        grid = QGridLayout(host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for index, (title, value, subtitle, accent) in enumerate(items):
            grid.addWidget(kpi(host, title, value, subtitle, accent), index // columns, index % columns)
        for column in range(columns):
            grid.setColumnStretch(column, 1)
        return host

    def _pct(self, value, digits=1):
        """Format a metric as a percentage, tolerating missing values."""
        try:
            if value is None or np.isnan(float(value)):
                return "n/a"
            return f"{float(value) * 100:.{digits}f}%"
        except (TypeError, ValueError):
            return "n/a"

    def _num(self, value):
        """Format a count without failing on missing values."""
        try:
            if value is None or np.isnan(float(value)):
                return "—"
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)

    def _operating(self):
        """Return the active tuned operating point or the default fusion metrics."""
        threshold = float(self.session.threshold or 0.5)
        points = self.session.tuning.get("test_operating_points", {})
        return points.get(f"tuned_f1_{threshold:.2f}", self.session.results.get(FUSION_NAME, {}))

    def _fusion_error_rate(self):
        """Return fusion errors, test rows and their dataset-level rate."""
        operating = self._operating()
        error = self.session.error or {}
        fp = operating.get("FP", error.get("false_alarms", 0)) or 0
        fn = operating.get("FN", error.get("missed_attacks", 0)) or 0
        total = len(self.session.test) if self.session.test is not None else 0
        if not total:
            return int(fp + fn), 0, None
        return int(fp + fn), total, int(fp + fn) / total

    def _truth_details(self, result):
        """Describe ground truth and each committee outcome without a reveal step."""
        truth = "attack" if int(result["truth"]) == 1 else "normal"

        def outcome(predicted):
            """Classify one test row as correct, missed attack or false alarm."""
            predicted = str(predicted).lower()
            if predicted == truth:
                return "correct"
            if truth == "attack":
                return f"missed attack (predicted {predicted}; false negative)"
            return f"false alarm (predicted {predicted}; false positive)"

        majority = outcome(result["decision"])
        fusion = outcome(result["fusion_decision"])
        color = GREEN if majority == "correct" and fusion == "correct" else RED
        return truth, majority, fusion, color

    def _set_badge(self, widget, text, color):
        """Set badge text and semantic color."""
        widget.setText(text)
        widget.setStyleSheet(
            f"background: {PANEL_ALT}; border: 1px solid {color}; border-radius: 6px; "
            f"padding: 5px 9px; color: {color}; font-weight: 700;"
        )

    def _draw_chart(self, parent_layout, key, height=320):
        """Generate a chart in a worker and embed it as a Qt canvas."""
        parent = parent_layout.parentWidget()
        host = QFrame(parent)
        host.setObjectName("PreviewCard")
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(8, 8, 8, 8)
        loading = label("Generating from the active session…", 10, MUTED)
        host_layout.addWidget(loading)
        parent_layout.addWidget(host)
        token = self._page_token
        generation = self._session_generation

        def work():
            """Build one session chart off the UI thread and post it back."""
            try:
                figure = gui_charts.build_session(key, self.session)
                self._post(self._chart_ready, host, loading, figure, token, generation, height)
            except Exception as exc:  # noqa: BLE001
                self._post(self._chart_error, host, loading, str(exc), token, generation)

        threading.Thread(target=work, daemon=True).start()

    def _chart_ready(self, host, loading, figure, token, generation, height=320):
        """Embed a generated figure if its page and session are still current."""
        if token != self._page_token or generation != self._session_generation:
            return
        try:
            _clear_layout(host.layout())
            host.layout().addWidget(ChartView(figure, host, height=height, toolbar=True))
        except RuntimeError:
            return

    def _chart_error(self, host, loading, message, token, generation):
        """Show a chart error without crashing the page."""
        if token != self._page_token or generation != self._session_generation:
            return
        try:
            loading.setText(f"Chart could not be generated: {message}")
            loading.setStyleSheet(f"color: {RED};")
        except RuntimeError:
            pass

    def _open_path(self, path):
        """Open a local folder or file using the operating system."""
        try:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not open path", str(exc))

    # -------------------------------------------------------- dashboard --
    def _dashboard_page_links(self, layout):
        """Provide one visible shortcut to every other workspace page."""
        frame, body = card(layout.parentWidget(), "Open a workspace", "Jump directly to any page")
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        destinations = [(key, title) for key, title in PAGES if key != "dashboard"]
        for index, (key, title) in enumerate(destinations):
            grid.addWidget(
                button(title, lambda checked=False, k=key: self.show_page(k), secondary=True),
                index // 3,
                index % 3,
            )
        for column in range(3):
            grid.setColumnStretch(column, 1)
        body.addWidget(grid_host)
        layout.addWidget(frame)

    def page_dashboard(self):
        """Show only the decision-critical dashboard content."""
        wrap, layout = self._page_wrap()
        self._dashboard_page_links(layout)
        if not self.session._loaded:
            self._page_empty(
                layout,
                "Start with a dataset",
                "Load the official project or train the same five-model committee on your own CSVs. "
                "The dashboard will then show fusion, voting and error trade-offs from that active run.",
                "Choose my CSVs",
                lambda: self.show_page("mydata"),
            )
            layout.addWidget(button("Run official pipeline", lambda: self.show_page("pipeline"), secondary=True))
            return

        threshold = float(self.session.threshold)
        operating = self._operating()
        fusion = self.session.results.get(FUSION_NAME, {})
        majority = self.session.results.get(MAJORITY_NAME, {})
        fp = operating.get("FP", fusion.get("FP", 0))
        tn = operating.get("TN", fusion.get("TN", 0))
        fpr = fp / (tn + fp) if (tn + fp) else 0
        hero, body = card(wrap, "Five models. Two ways to decide.", self.session.name)
        body.addWidget(
            label(
                "Each model produces an attack score and a vote. Majority voting flags a flow when "
                "at least 3 of 5 vote attack; score fusion averages the five scores and compares "
                f"the mean with the validation-tuned threshold ({threshold:.2f}). "
                "This page deliberately keeps one comparison chart; detailed ROC, PR and error views are in their own pages.",
                11,
                TEXT,
                wrap=True,
            )
        )
        actions = QWidget()
        actions_layout = QHBoxLayout(actions)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.addWidget(button("Analyze a flow", lambda: self.show_page("analyze"), primary=True))
        actions_layout.addWidget(button("Generate charts", lambda: self.show_page("charts"), secondary=True))
        actions_layout.addWidget(button("Use my CSVs", lambda: self.show_page("mydata"), secondary=True))
        actions_layout.addStretch(1)
        body.addWidget(actions)
        layout.addWidget(hero)

        items = [
            ("Fusion F1", self._pct(operating.get("f1", fusion.get("f1"))), f"tuned threshold {threshold:.2f}", ACCENT),
            ("Attack recall", self._pct(operating.get("recall", fusion.get("recall"))), f"{self._num(operating.get('FN', fusion.get('FN')))} missed attacks", GREEN),
            ("False alarms", self._num(fp), f"{fpr * 100:.1f}% of normal flows", AMBER),
            ("Voting recall", self._pct(majority.get("recall")), "3 of 5 models vote attack", ACCENT_2),
        ]
        layout.addWidget(self._kpi_grid(items))

        comparison = QWidget()
        comparison_layout = QGridLayout(comparison)
        comparison_layout.setContentsMargins(0, 0, 0, 0)
        comparison_layout.setSpacing(12)
        comparison_layout.setColumnStretch(0, 3)
        comparison_layout.setColumnStretch(1, 2)
        chart_card, chart_body = card(comparison, "Model comparison", "five voters + both committee rules")
        chart_body.addWidget(label(CHART_DESCRIPTIONS["metrics"], 10, MUTED, wrap=True))
        self._draw_chart(chart_body, "metrics", height=260)
        comparison_layout.addWidget(chart_card, 0, 0)

        workflow_card, workflow_body = card(comparison, "How the decision is made", "the supervisor's required fusion")
        workflow_body.addWidget(label("1  Five independent voters", 11, ACCENT, True))
        model_row = QWidget()
        model_layout = QGridLayout(model_row)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.setSpacing(5)
        for index, name in enumerate(self.session.models):
            short = name.replace("Logistic Regression", "LogReg").replace("k-NN (k=5)", "k-NN")
            model_layout.addWidget(badge(short, TEXT), index // 3, index % 3)
        workflow_body.addWidget(model_row)
        workflow_body.addWidget(label("2  Combine the evidence", 11, ACCENT, True))
        workflow_body.addWidget(label("MAJORITY  ≥3 / 5 votes  →  hard decision", 11, TEXT, True, wrap=True))
        workflow_body.addWidget(label(f"FUSION  mean of 5 scores  ≥  {threshold:.2f}  →  confidence decision", 11, TEXT, True, wrap=True))
        workflow_body.addWidget(label("3  Explain the result", 11, ACCENT, True))
        workflow_body.addWidget(label("RF importance, permutation importance and logistic coefficients show which flow features drive the verdict.", 10, MUTED, wrap=True))
        comparison_layout.addWidget(workflow_card, 0, 1)
        layout.addWidget(comparison)

        bottom = QWidget()
        bottom_layout = QGridLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(12)
        bottom_layout.setColumnStretch(0, 3)
        bottom_layout.setColumnStretch(1, 2)
        insight_card, insight_body = card(bottom, "What the numbers say", "security reading")
        insight_body.addWidget(label(self._insights_text(operating, fusion, majority), 11, TEXT, wrap=True))
        bottom_layout.addWidget(insight_card, 0, 0)
        explain_card, explain_body = card(bottom, "Explainability + run context", "active session")
        explain_body.addWidget(label("\n".join(self._explainability_lines()), 10, TEXT, wrap=True))
        bottom_layout.addWidget(explain_card, 0, 1)
        layout.addWidget(bottom)

    def _insights_text(self, operating, fusion, majority):
        """Write a concise, data-backed security interpretation."""
        fp = operating.get("FP", fusion.get("FP", 0))
        tn = operating.get("TN", fusion.get("TN", 0))
        fn = operating.get("FN", fusion.get("FN", 0))
        tp = operating.get("TP", fusion.get("TP", 0))
        fpr = fp / (tn + fp) if (tn + fp) else 0
        worst = self.session.error.get("worst_family", "")
        worst_text = ""
        if worst:
            row = next((item for item in self.session.error.get("by_family", []) if item.get("family") == worst), None)
            if row:
                worst_text = f" {worst} is the largest family error source ({row.get('missed', 0):,} missed of {row.get('attacks', 0):,})."
        return (
            f"Fusion catches {tp:,} of {tp + fn:,} attacks ({self._pct(operating.get('recall'))}) "
            f"and raises {fp:,} false alarms ({fpr * 100:.1f}% FPR). "
            f"Majority voting reaches {self._pct(majority.get('recall'))} recall but has no continuous ROC score."
            f"{worst_text} Use Error Analysis to review the actual failed flows."
        )

    def _explainability_lines(self):
        """Summarize active-model explanations and run metadata."""
        lines = []
        for kind, title in (("rf", "Top RF features"), ("lr", "Top LR drivers")):
            try:
                series = gui_charts._feature_series(self.session, kind)
                if kind == "lr" and isinstance(series, pd.DataFrame):
                    top = series.reindex(series["coef"].abs().sort_values(ascending=False).index).head(5)
                    names = top["feature"].astype(str).tolist()
                elif series is not None:
                    names = [str(index) for index in series.head(5).index]
                else:
                    names = []
                lines.append(f"{title}: " + (", ".join(names) if names else "compute from the active model"))
            except Exception:  # noqa: BLE001
                lines.append(f"{title}: unavailable for this run")
        metadata = self.session.metadata or {}
        if metadata.get("train_rows") is not None:
            lines.append(f"Rows: {metadata['train_rows']:,} train / {metadata.get('test_rows', len(self.session.test)):,} test")
        else:
            lines.append(f"Rows: official train metadata unavailable / {len(self.session.test):,} test")
        lines.append(f"Encoded features: {len(self.session.feat_names or [])} · threshold: {self.session.threshold:.2f}")
        ci = self.session.tuning.get("bootstrap_ci_95", {})
        if ci.get("f1"):
            lines.append(f"Fusion F1 95% CI: {self._pct(ci['f1'][0])}–{self._pct(ci['f1'][1])}")
        return lines

    # ------------------------------------------------------ analyze flow --
    def page_analyze(self):
        """Build the larger, readable single-flow analysis workspace."""
        wrap, layout = self._page_wrap()
        if not self.session._loaded:
            self._page_empty(
                layout,
                "No detector loaded",
                "Run the official pipeline or train on your CSVs before analyzing flows.",
                "Open My CSVs",
                lambda: self.show_page("mydata"),
            )
            return

        controls, body = card(wrap, "Choose a test flow", "one-based row numbers · ground truth shown immediately")
        body.addWidget(label(f"{self.session.name} · {len(self.session.test):,} test flows · threshold {self.session.threshold:.2f}", 10, GREEN))
        body.addWidget(
            label(
                "Random row samples every test row equally; it does not filter by the CSV label. "
                "A normal row can therefore be predicted attack (a false alarm), while an attack row "
                "can be predicted normal (a missed attack).",
                10,
                MUTED,
                wrap=True,
            )
        )
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(button("Random row", self._pick, secondary=True))
        row_layout.addWidget(label(f"Row (1–{len(self.session.test):,})", 11, TEXT, True))
        self.flow_spin = QSpinBox()
        self.flow_spin.setRange(1, len(self.session.test))
        self.flow_spin.setValue(1)
        self.flow_spin.setMinimumWidth(110)
        self.flow_spin.setToolTip(f"Enter a one-based test row from 1 to {len(self.session.test)}")
        row_layout.addWidget(self.flow_spin)
        row_layout.addWidget(button("Show flow", self._pick_index, primary=True))
        row_layout.addStretch(1)
        body.addWidget(row)
        layout.addWidget(controls)

        splitter = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(12)

        feature_card, feature_body = card(left, "Raw flow features", "all columns from the active test CSV")
        self.flow_table = DataTable(["Field", "Value"])
        self.flow_table.setMinimumHeight(460)
        feature_body.addWidget(self.flow_table)
        left_layout.addWidget(feature_card)
        splitter.addWidget(left)

        verdict_card, verdict_body = card(right, "Committee verdict", "two decisions, shown separately")
        self.majority_badge = badge("—", MUTED)
        self.fusion_badge = badge("—", MUTED)
        verdict_row = QWidget()
        verdict_layout = QHBoxLayout(verdict_row)
        verdict_layout.setContentsMargins(0, 0, 0, 0)
        verdict_layout.addWidget(self.majority_badge)
        verdict_layout.addWidget(self.fusion_badge)
        verdict_layout.addStretch(1)
        verdict_body.addWidget(verdict_row)
        self.vote_line = label("Select a flow to see all five model scores.", 11, TEXT, wrap=True)
        verdict_body.addWidget(self.vote_line)
        self.model_rows = []
        for name in self.session.models:
            model_row = QFrame()
            model_row.setObjectName("Inset")
            model_layout = QHBoxLayout(model_row)
            model_layout.setContentsMargins(9, 5, 9, 5)
            model_layout.addWidget(label(name, 11, TEXT, True))
            bar = progress()
            bar.setMinimumWidth(150)
            model_layout.addWidget(bar, 1)
            score_label = label("—", 11, TEXT, True)
            score_label.setMinimumWidth(58)
            model_layout.addWidget(score_label)
            vote_label = badge("—", MUTED)
            model_layout.addWidget(vote_label)
            verdict_body.addWidget(model_row)
            self.model_rows.append({"name": name, "bar": bar, "score": score_label, "vote": vote_label})
        self.gauge = ScoreGauge()
        verdict_body.addWidget(self.gauge)
        right_layout.addWidget(verdict_card)
        splitter.addWidget(right)
        splitter.setSizes([430, 850])
        layout.addWidget(splitter, 1)

        lower = QWidget()
        lower_layout = QGridLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        lower_layout.setSpacing(12)
        lower_layout.setColumnStretch(0, 1)
        lower_layout.setColumnStretch(1, 2)
        truth_card, truth_body = card(lower, "Ground truth + exact outcome", "shown immediately · no reveal step")
        self.truth_label = label("Select a flow to see its true label and both committee outcomes.", 11, MUTED, wrap=True)
        truth_body.addWidget(self.truth_label)
        lower_layout.addWidget(truth_card, 0, 0)

        explain_card, explain_body = card(lower, "Why this flow?", "local permutation contributions across all five models")
        self.explain_button = button("Explain this flow", self._explain_current, primary=True)
        self.explain_button.setEnabled(False)
        explain_body.addWidget(self.explain_button)
        self.explain_status = label("Pick a flow, then ask why. Explanation runs only when you request it.", 10, MUTED, wrap=True)
        explain_body.addWidget(self.explain_status)
        self.explain_container = QWidget()
        self.explain_container_layout = QVBoxLayout(self.explain_container)
        self.explain_container_layout.setContentsMargins(0, 0, 0, 0)
        explain_body.addWidget(self.explain_container)
        lower_layout.addWidget(explain_card, 0, 1)
        layout.addWidget(lower)
        initial_position = self._last_flow[0] if self._last_flow else 0
        self.flow_spin.setValue(initial_position + 1)
        self._show_flow(initial_position)

    def _pick(self):
        """Select one uniformly random test row, without using its label."""
        position = int(self.rng.randint(len(self.session.test)))
        self.flow_spin.setValue(position + 1)
        self._show_flow(position)

    def _pick_index(self):
        """Show the one-based row chosen in the spin box."""
        self._show_flow(self.flow_spin.value() - 1)

    def _show_flow(self, position):
        """Render one flow, both decisions and its immediate ground-truth outcome."""
        try:
            result = self.session.classify(position)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not score flow", str(exc))
            return
        self._last_flow = (position, result)
        self._flow_explain_token += 1
        row = self.session.test.iloc[position]
        rows = []
        for column in row.index:
            value = row[column]
            rows.append([TableCell(str(column), str(column)), TableCell(str(value), str(value))])
        self.flow_table.set_rows(rows)

        majority = str(result["decision"]).upper()
        fusion = str(result["fusion_decision"]).upper()
        self._set_badge(self.majority_badge, f"MAJORITY: {majority}  ({result['n_votes']}/5)", RED if majority == "ATTACK" else GREEN)
        self._set_badge(self.fusion_badge, f"FUSION: {fusion}", RED if fusion == "ATTACK" else GREEN)
        self.vote_line.setText(
            f"Majority: {result['n_votes']}/5 attack votes  ·  fused score {result['fused']:.3f}  ·  "
            f"fusion threshold {self.session.threshold:.2f}"
        )
        for item, (name, score, vote) in zip(
            self.model_rows,
            zip(result["scores"].keys(), result["scores"].values(), result["votes"]),
        ):
            item["bar"].setValue(int(max(0, min(1, float(score))) * 1000))
            item["score"].setText(f"{score:.3f}")
            self._set_badge(item["vote"], "ATTACK" if vote else "NORMAL", RED if vote else GREEN)
        self.gauge.set_values(result["fused"], self.session.threshold)
        self.explain_button.setEnabled(True)
        _clear_layout(self.explain_container_layout)
        self.explain_status.setText("Explanation is on demand. Select ‘Explain this flow’ when you are ready.")
        self.explain_status.setStyleSheet(f"color: {MUTED};")
        self._reveal_truth()

    def _reveal_truth(self):
        """Show truth and exact outcomes immediately (the button was removed)."""
        if not self._last_flow:
            return
        position, result = self._last_flow
        truth, majority, fusion, color = self._truth_details(result)
        family = result.get("family") or "Unknown"
        error_count, total, rate = self._fusion_error_rate()
        dataset_text = (
            f"Test-set fusion error rate: {self._pct(rate, digits=2)} "
            f"({error_count:,} of {total:,} rows)."
            if rate is not None
            else "Test-set error rate is unavailable."
        )
        self.truth_label.setText(
            f"Row {position + 1} · Ground truth: {truth.upper()} · family: {family}\n"
            f"Majority: {majority}\nFusion: {fusion}\n{dataset_text}"
        )
        self.truth_label.setStyleSheet(f"color: {color};")

    def _explain_current(self):
        """Compute a local explanation only after an explicit button click."""
        if not self._last_flow:
            return
        position = self._last_flow[0]
        session = self.session
        self._flow_explain_token += 1
        token = self._flow_explain_token
        self.explain_button.setEnabled(False)
        self.explain_status.setText("Computing permutation contributions…")
        self.explain_status.setStyleSheet(f"color: {AMBER};")

        def work():
            """Compute per-flow explanation features off the UI thread."""
            try:
                features = session.explain_flow(position, n_repeats=3, background=32)
                self._post(self._show_explain, features, token)
            except Exception as exc:  # noqa: BLE001
                self._post(self._show_explain_error, str(exc), token)

        threading.Thread(target=work, daemon=True).start()

    def _show_explain(self, features, token):
        """Display the strongest local feature contributions."""
        if token != self._flow_explain_token:
            return
        self.explain_button.setEnabled(True)
        _clear_layout(self.explain_container_layout)
        if not features:
            self.explain_status.setText("No feature contributions are available for this flow.")
            return
        scale = max((abs(item["drop"]) for item in features), default=1.0) or 1.0
        self.explain_container_layout.addWidget(label(f"Baseline fused score: {features[0]['baseline']:.3f}", 10, MUTED))
        for item in features[:7]:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(label(item["feature"], 10, TEXT, True))
            bar = progress()
            bar.setValue(int(min(abs(item["drop"]) / scale, 1.0) * 1000))
            row_layout.addWidget(bar, 1)
            color = ACCENT if item["drop"] >= 0 else AMBER
            row_layout.addWidget(label(f"{item['drop']:+.3f}", 10, color, True))
            self.explain_container_layout.addWidget(row)
        self.explain_status.setText("Positive drop = shuffling the feature lowers the fused attack score. This is approximate, not causal.")
        self.explain_status.setStyleSheet(f"color: {GREEN};")

    def _show_explain_error(self, message, token):
        """Show a local explanation failure."""
        if token != self._flow_explain_token:
            return
        self.explain_button.setEnabled(True)
        self.explain_status.setText(f"Explanation failed: {message}")
        self.explain_status.setStyleSheet(f"color: {RED};")

    # ------------------------------------------------------------- my data --
    def page_mydata(self):
        """Build the file-driven training workspace with visible run output."""
        wrap, layout = self._page_wrap()
        frame, body = card(wrap, "Train the five-model detector on your files", "same models, voting, fusion and explainability as the official pipeline")
        body.addWidget(label("Both CSVs need a binary 'label' column (0 = normal, 1 = attack), the same feature columns, and both classes. 'attack_cat' is optional and is used only for family error analysis.", 11, TEXT, wrap=True))
        self.train_edit = self._file_row(body, "Training CSV", self.train_path, True)
        self.test_edit = self._file_row(body, "Test CSV", self.test_path, False)
        official_row = QWidget()
        official_layout = QHBoxLayout(official_row)
        official_layout.setContentsMargins(0, 0, 0, 0)
        official_layout.addWidget(button("Use official training file", lambda: self._use_official_file(True), secondary=True))
        official_layout.addWidget(button("Use official test file", lambda: self._use_official_file(False), secondary=True))
        official_layout.addWidget(button("Back to official results", self._load_official, secondary=True))
        official_layout.addStretch(1)
        body.addWidget(official_row)
        body.addWidget(label("Preprocessing is fitted on training data only. The k-NN practicality cap and validation-only threshold tuning are applied automatically.", 10, MUTED, wrap=True))
        self.custom_run_button = button("Train five models on my CSVs", self._start_custom, primary=True)
        body.addWidget(self.custom_run_button)
        self.custom_progress = progress()
        self.custom_progress.setTextVisible(True)
        body.addWidget(self.custom_progress)
        self.custom_status = label(self._custom_state["status"], 11, self._custom_state["color"], wrap=True)
        body.addWidget(self.custom_status)
        body.addWidget(label("Run output — model metrics, tuning and stage messages", 10, TEXT, True))
        self.custom_log_toggle = QToolButton()
        self.custom_log_toggle.setText("Hide run output")
        self.custom_log_toggle.setCheckable(True)
        self.custom_log_toggle.setChecked(self._custom_state["log_visible"])
        self.custom_log_toggle.toggled.connect(self._set_custom_log_visible)
        body.addWidget(self.custom_log_toggle)
        self.custom_log = QPlainTextEdit()
        self.custom_log.setReadOnly(True)
        self.custom_log.setMaximumHeight(220)
        self.custom_log.setPlainText("\n".join(self._custom_log_lines))
        self.custom_log.setVisible(self._custom_state["log_visible"])
        body.addWidget(self.custom_log)
        self.custom_summary = QWidget()
        self.custom_summary_layout = QVBoxLayout(self.custom_summary)
        self.custom_summary_layout.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.custom_summary)
        layout.addWidget(frame)
        self._render_custom_state()

    def _file_row(self, parent_layout, title, path, is_train):
        """Create one file picker row and return its path editor."""
        row = QFrame()
        row.setObjectName("Inset")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(10, 7, 10, 7)
        row_layout.addWidget(label(title, 11, TEXT, True))
        editor = QLineEdit(path or "No file chosen")
        editor.setReadOnly(True)
        row_layout.addWidget(editor, 1)

        def choose():
            """Open a CSV file dialog and store the chosen path for train or test."""
            selected = QFileDialog.getOpenFileName(self, f"Choose {title}", "", "CSV files (*.csv);;All files (*)")[0]
            if not selected:
                return
            if is_train:
                self.train_path = selected
            else:
                self.test_path = selected
            editor.setText(selected)

        row_layout.addWidget(button("Browse…", choose, secondary=True))
        parent_layout.addWidget(row)
        return editor

    def _use_official_file(self, is_train):
        """Fill a picker with the repository's official CSV."""
        path = str(TRAIN_CSV if is_train else TEST_CSV)
        if is_train:
            self.train_path = path
            self.train_edit.setText(path)
        else:
            self.test_path = path
            self.test_edit.setText(path)

    def _append_text(self, widget, text):
        """Append a line to a read-only plain-text widget."""
        if text:
            widget.appendPlainText(text.rstrip())
            widget.verticalScrollBar().setValue(widget.verticalScrollBar().maximum())

    def _set_custom_log_visible(self, visible):
        """Retain the run-output visibility preference across page visits."""
        self._custom_state["log_visible"] = bool(visible)
        if not hasattr(self, "custom_log"):
            return
        self.custom_log_toggle.setText("Hide run output" if visible else "Show run output")
        self.custom_log.setVisible(bool(visible))

    def _append_custom_log(self, text, token=None):
        """Append worker output to retained state and the visible log."""
        if token is not None and token != self._job_token:
            return
        if not text or not text.strip():
            return
        line = text.rstrip()
        self._custom_log_lines.append(line)
        if self.current == "mydata" and hasattr(self, "custom_log"):
            self._append_text(self.custom_log, line)

    def _render_custom_state(self):
        """Render retained CSV-run status, progress, output and summary."""
        if not hasattr(self, "custom_status"):
            return
        state = self._custom_state
        self.custom_run_button.setEnabled(not state["running"] and not self._busy)
        self.custom_progress.setValue(int(state["progress"]))
        self.custom_progress.setTextVisible(True)
        self.custom_progress.setFormat("%p%")
        self.custom_status.setText(state["status"])
        self.custom_status.setStyleSheet(f"color: {state['color']};")
        visible = bool(state["log_visible"])
        self.custom_log_toggle.blockSignals(True)
        self.custom_log_toggle.setChecked(visible)
        self.custom_log_toggle.blockSignals(False)
        self.custom_log_toggle.setText("Hide run output" if visible else "Show run output")
        self.custom_log.setVisible(visible)
        self.custom_log.setPlainText("\n".join(self._custom_log_lines))
        _clear_layout(self.custom_summary_layout)
        if state["summary"] is None:
            return
        self.custom_summary_layout.addWidget(label("Last custom CSV run — headline results", 14, TEXT, True))
        columns = 5 if len(state["summary"]) > 4 else 4
        self.custom_summary_layout.addWidget(self._kpi_grid(state["summary"], columns=columns))
        actions = QWidget()
        actions_layout = QHBoxLayout(actions)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.addWidget(button("Analyze a flow", lambda: self.show_page("analyze"), primary=True))
        actions_layout.addWidget(button("Open charts", lambda: self.show_page("charts"), secondary=True))
        actions_layout.addWidget(button("Open custom results", lambda: self._open_path(CUSTOM_ROOT), secondary=True))
        self.custom_summary_layout.addWidget(actions)

    def _start_custom(self):
        """Start a custom five-model run in a worker thread."""
        if self._busy:
            return
        if not self.train_path or not self.test_path:
            QMessageBox.warning(self, "Missing files", "Choose both a training and a test CSV.")
            return
        self._busy = True
        self._job_token += 1
        token = self._job_token
        train_path, test_path = self.train_path, self.test_path
        session = Session()
        self._custom_log_lines = [
            f"Training {Path(train_path).name} → {Path(test_path).name}",
            "=== custom run ===",
        ]
        self._custom_state.update(
            status="Starting custom run…",
            color=ACCENT,
            progress=0,
            running=True,
            summary=None,
        )
        self._render_custom_state()
        self._status("Custom run running", AMBER)

        class QueueWriter:
            def __init__(self, app):
                """File-like object that forwards writes to the GUI worker queue."""
                self.app = app

            def write(self, text):
                """Write redirected stdout text into the GUI log queue."""
                if text and text.strip():
                    self.app._post(self.app._append_custom_log, text, token)

            def flush(self):
                """No-op flush to satisfy the file-like interface."""

        def work():
            """Run the custom-data pipeline off the UI thread."""
            def stage(key, name, detail):
                """Report one pipeline stage to the GUI log."""
                self._post(self._custom_stage, token, key, name, detail)

            try:
                with contextlib.redirect_stdout(QueueWriter(self)):
                    session.run_custom(train_path, test_path, progress=stage)
                self._post(self._finish_custom, token, session)
            except Exception as exc:  # noqa: BLE001
                self._post(self._fail_custom, token, f"{exc}\n{traceback.format_exc()}")

        threading.Thread(target=work, daemon=True).start()

    def _custom_stage(self, token, key, name, detail):
        """Update retained custom-run progress from a worker callback."""
        if token != self._job_token:
            return
        self._custom_state["progress"] = int(STAGE_FRACTION.get(key, 0.05) * 1000)
        self._custom_state["status"] = f"{name} — {detail}"
        self._custom_state["color"] = ACCENT
        self._append_custom_log(f"[{key}] {name}: {detail}", token)
        if self.current == "mydata" and hasattr(self, "custom_status"):
            self._render_custom_state()

    def _finish_custom(self, token, run_session=None):
        """Finish a custom run and retain its active-run summary."""
        if token != self._job_token:
            return
        if run_session is not None:
            self.session = run_session
        self._busy = False
        operating = self._operating()
        error_count, total, rate = self._fusion_error_rate()
        items = [
            ("Training rows", self._num(len(self.session.train)), "active training CSV", ACCENT),
            ("Test flows", self._num(len(self.session.test)), "active test CSV", ACCENT),
            ("Fusion F1", self._pct(operating.get("f1")), f"threshold {self.session.threshold:.2f}", GREEN),
            ("Attack recall", self._pct(operating.get("recall")), f"{self._num(operating.get('FN'))} missed", AMBER),
            ("Test error rate", self._pct(rate, digits=2), f"{error_count:,} of {total:,} rows", RED),
        ]
        self._custom_state.update(
            status=f"Complete — {len(self.session.test):,} test flows scored",
            color=GREEN,
            progress=1000,
            running=False,
            summary=items,
        )
        self._append_custom_log("Done — metrics, tables and explanations are ready.", token)
        self._update_source_card()
        self._status("Custom data ready", GREEN)
        self._session_changed()
        if self.current == "mydata" and hasattr(self, "custom_status"):
            self._render_custom_state()

    def _fail_custom(self, token, message):
        """Report a custom training failure and restore the controls."""
        if token != self._job_token:
            return
        self._busy = False
        self._custom_state.update(
            status="Run failed — see the run output for details.",
            color=RED,
            running=False,
        )
        self._append_custom_log(message, token)
        self._status("Custom run failed", RED)
        if self.current == "mydata" and hasattr(self, "custom_status"):
            self._render_custom_state()
            QMessageBox.warning(self, "Custom run failed", str(message).split("\n")[0])

    # ------------------------------------------------------------- charts --
    def page_charts(self):
        """Build an explicit, active-session chart generator."""
        wrap, layout = self._page_wrap()
        if not self.session._loaded:
            self._page_empty(
                layout,
                "No active dataset",
                "Choose your CSVs or load the official project before generating charts.",
                "Open My CSVs",
                lambda: self.show_page("mydata"),
            )
            return
        frame, body = card(wrap, "Chart source: active CSV run", "figures are generated on demand; no saved PNG previews are loaded")
        body.addWidget(label(f"{self.session.name} · {len(self.session.test):,} test flows · fusion threshold {self.session.threshold:.2f}", 11, TEXT))
        body.addWidget(label("Choose a chart and press Generate chart. ROC, PR and permutation charts may take longer because they use the active fitted models and test rows.", 10, MUTED, wrap=True))
        controls = QWidget()
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        self.chart_selector = QComboBox()
        for key, title in gui_charts.session_chart_choices(self.session):
            self.chart_selector.addItem(title, key)
        controls_layout.addWidget(self.chart_selector, 1)
        self.generate_chart_button = button("Generate chart", self._generate_chart, primary=True)
        controls_layout.addWidget(self.generate_chart_button)
        controls_layout.addWidget(button("Use my CSVs", lambda: self.show_page("mydata"), secondary=True))
        body.addWidget(controls)
        self.chart_description = label(CHART_DESCRIPTIONS.get(self.chart_selector.currentData(), ""), 10, MUTED, wrap=True)
        body.addWidget(self.chart_description)
        self.chart_selector.currentIndexChanged.connect(self._chart_selection_changed)
        layout.addWidget(frame)

        preview_card, preview_body = card(wrap, "Chart preview", "Qt canvas with zoom, pan and export controls")
        self.chart_preview_status = label("Choose a chart, then click Generate chart.", 10, MUTED)
        preview_body.addWidget(self.chart_preview_status)
        self.chart_preview = QFrame()
        self.chart_preview.setObjectName("PreviewCard")
        self.chart_preview_layout = QVBoxLayout(self.chart_preview)
        self.chart_preview_layout.setContentsMargins(8, 8, 8, 8)
        self.chart_preview_layout.addWidget(label("No chart generated yet.", 11, MUTED))
        preview_body.addWidget(self.chart_preview, 1)
        layout.addWidget(preview_card, 1)
        self._current_chart_key = self.chart_selector.currentData()

    def _chart_selection_changed(self, _index=0):
        """Update the description without silently generating a heavy chart."""
        self._current_chart_key = self.chart_selector.currentData()
        self.chart_description.setText(CHART_DESCRIPTIONS.get(self._current_chart_key, ""))
        self.chart_preview_status.setText("Selection changed — click Generate chart to draw it.")
        self.chart_preview_status.setStyleSheet(f"color: {MUTED};")

    def _generate_chart(self):
        """Generate the selected chart from the current session."""
        key = self.chart_selector.currentData()
        if not key:
            return
        self._current_chart_key = key
        self._chart_token += 1
        token = self._chart_token
        generation = self._session_generation
        _clear_layout(self.chart_preview_layout)
        loading = label("Generating from the active session…", 11, AMBER)
        self.chart_preview_layout.addWidget(loading)
        self.chart_preview_status.setText("Generating — the UI remains available.")
        self.chart_preview_status.setStyleSheet(f"color: {AMBER};")
        self.generate_chart_button.setEnabled(False)

        def work():
            """Build a custom-session chart off the UI thread."""
            try:
                figure = gui_charts.build_session(key, self.session)
                self._post(self._chart_preview_ready, figure, token, generation)
            except Exception as exc:  # noqa: BLE001
                self._post(self._chart_preview_error, str(exc), token, generation)

        threading.Thread(target=work, daemon=True).start()

    def _chart_preview_ready(self, figure, token, generation):
        """Embed a selected chart after its worker finishes."""
        if token != self._chart_token or generation != self._session_generation:
            return
        self.generate_chart_button.setEnabled(True)
        _clear_layout(self.chart_preview_layout)
        self.chart_preview_layout.addWidget(ChartView(figure, self.chart_preview, height=430, toolbar=True))
        self.chart_preview_status.setText("Generated from the active CSV run — no saved PNG loaded.")
        self.chart_preview_status.setStyleSheet(f"color: {GREEN};")

    def _chart_preview_error(self, message, token, generation):
        """Show a selected-chart generation error."""
        if token != self._chart_token or generation != self._session_generation:
            return
        self.generate_chart_button.setEnabled(True)
        _clear_layout(self.chart_preview_layout)
        self.chart_preview_layout.addWidget(label(f"Chart could not be generated: {message}", 11, RED, wrap=True))
        self.chart_preview_status.setText("Generation failed")
        self.chart_preview_status.setStyleSheet(f"color: {RED};")

    # ------------------------------------------------------------- tables --
    def page_tables(self):
        """Build a native Qt metric/table browser for only the active run."""
        wrap, layout = self._page_wrap()
        if not self.session._loaded:
            self._page_empty(
                layout,
                "No tables available",
                "Load a dataset or complete a run before browsing tables.",
                "Open My CSVs",
                lambda: self.show_page("mydata"),
            )
            return
        frame, body = card(wrap, "Active-run tables", "CSV metrics, JSON metadata and rows from your active test file")
        controls = QWidget()
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        self.table_selector = QComboBox()
        controls_layout.addWidget(self.table_selector, 1)
        self.table_search = QLineEdit()
        self.table_search.setPlaceholderText("Search rows…")
        self.table_search.textChanged.connect(self._filter_table)
        controls_layout.addWidget(self.table_search)
        controls_layout.addWidget(button("Refresh", self._refresh_tables, secondary=True))
        self.open_table_button = button("Open file", self._open_selected_table, secondary=True)
        controls_layout.addWidget(self.open_table_button)
        body.addWidget(controls)
        layout.addWidget(frame)

        table_card, table_body = card(wrap, "Table viewer", "click a column heading to sort")
        self.table_head = label("No table loaded", 13, TEXT, True)
        table_body.addWidget(self.table_head)
        self.table_host = QFrame()
        self.table_host_layout = QVBoxLayout(self.table_host)
        self.table_host_layout.setContentsMargins(0, 0, 0, 0)
        table_body.addWidget(self.table_host, 1)
        self.table_status = label("", 10, MUTED)
        table_body.addWidget(self.table_status)
        layout.addWidget(table_card, 1)
        self.table_selector.currentIndexChanged.connect(
            lambda _index: self._load_table(self.table_selector.currentData())
        )
        self._refresh_tables()

    def _refresh_tables(self, _checked=False):
        """List tables from the active run, never mixing official and custom files."""
        if not hasattr(self, "table_selector"):
            return
        previous = self.table_selector.currentText()
        self._table_map = {"active_test": None}
        directories = [self.session.tables_dir]
        self._table_map.update({path.name: path for path in sorted(directories[0].glob("*.csv"))})
        self._table_map.update({path.name: path for path in sorted(self.session.metrics_dir.glob("*.json"))})
        self.table_selector.blockSignals(True)
        self.table_selector.clear()
        self.table_selector.addItem("Active test rows (first 500)", "active_test")
        for name in self._table_map:
            if name != "active_test":
                self.table_selector.addItem(name, name)
        self.table_selector.blockSignals(False)
        index = self.table_selector.findText(previous)
        if index < 0:
            index = self.table_selector.findData("metrics_summary.csv")
        index = max(index, 0)
        self.table_selector.setCurrentIndex(index)
        self._load_table(self.table_selector.currentData())

    def _on_table_selected(self, name):
        """Load the table selected in the combo box."""
        self._load_table(name)

    def _load_table(self, name, token=None):
        """Read a CSV/JSON or the active test rows in a worker."""
        if name not in self._table_map:
            return
        self._table_token += 1
        token = self._table_token if token is None else token
        generation = self._session_generation
        path = self._table_map[name]
        self.table_status.setText("Loading…")
        self.table_status.setStyleSheet(f"color: {ACCENT};")

        def work():
            """Read a results table off the UI thread."""
            try:
                if name == "active_test":
                    frame = self.session.test.head(MAX_TABLE_ROWS)
                    rows, columns, is_json, raw = frame.values.tolist(), list(frame.columns), False, None
                else:
                    rows, columns, is_json, raw = self._read_table(path)
                self._post(self._show_table, name, rows, columns, is_json, raw, None, token, generation)
            except Exception as exc:  # noqa: BLE001
                self._post(self._show_table, name, None, None, False, None, str(exc), token, generation)

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _read_table(path):
        """Return rows, columns, JSON flag and raw JSON for a result file."""
        path = Path(path)
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
            return frame.head(MAX_TABLE_ROWS).values.tolist(), list(frame.columns), False, None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data and isinstance(data[0], dict):
            columns = list(dict.fromkeys(key for row in data for key in row))
            rows = [[App._cell(row.get(column)) for column in columns] for row in data[:MAX_TABLE_ROWS]]
            return rows, columns, False, None
        if isinstance(data, dict):
            dictionaries = {key: value for key, value in data.items() if isinstance(value, dict)}
            if dictionaries:
                columns = list(dict.fromkeys(key for value in dictionaries.values() for key in value))
                rows = [[key] + [App._cell(value.get(column)) for column in columns] for key, value in dictionaries.items()]
                return rows[:MAX_TABLE_ROWS], ["approach"] + columns, False, None
            return None, None, True, json.dumps(data, indent=2)
        return None, None, True, json.dumps(data, indent=2)

    @staticmethod
    def _cell(value):
        """Format a nested JSON value for a table cell."""
        if isinstance(value, (dict, list, tuple)):
            text = json.dumps(value)
            return text if len(text) <= 80 else text[:77] + "…"
        if isinstance(value, float) and np.isnan(value):
            return "—"
        return str(value) if value is not None else "—"

    def _show_table(self, name, rows, columns, is_json, raw, error, token, generation):
        """Render a loaded table or JSON document."""
        if token != self._table_token or generation != self._session_generation:
            return
        _clear_layout(self.table_host_layout)
        self.table = None
        self.table_head.setText(name)
        self._table_path = self._table_map.get(name)
        self.open_table_button.setEnabled(self._table_path is not None)
        if error:
            self.table_host_layout.addWidget(label(f"Could not load table: {error}", 11, RED, wrap=True))
            self.table_status.setText("Load failed")
            self.table_status.setStyleSheet(f"color: {RED};")
            return
        if is_json:
            viewer = QPlainTextEdit()
            viewer.setReadOnly(True)
            viewer.setPlainText(raw or "")
            self.table_host_layout.addWidget(viewer)
            self.table_status.setText("JSON document")
            self.table_status.setStyleSheet(f"color: {MUTED};")
            return
        self.table = DataTable(columns)
        self.table.set_rows(rows)
        self.table_host_layout.addWidget(self.table)
        self.table_status.setText(f"{len(rows):,} rows shown (maximum {MAX_TABLE_ROWS:,}) · search or click a heading to sort")
        self.table_status.setStyleSheet(f"color: {MUTED};")

    def _filter_table(self, _text=""):
        """Filter the currently visible table rows."""
        if not hasattr(self, "table") or not isinstance(getattr(self, "table", None), DataTable):
            return
        visible = self.table.filter_rows(self.table_search.text())
        self.table_status.setText(f"{visible:,} of {self.table.rowCount():,} rows match the search")

    def _open_selected_table(self):
        """Open the selected result file in the OS application."""
        if self._table_path is not None:
            self._open_path(self._table_path)

    # -------------------------------------------------------- error analysis --
    def page_errors(self):
        """Build an actionable error-analysis and triage workspace."""
        wrap, layout = self._page_wrap()
        if not self.session._loaded or not self.session.error:
            self._page_empty(
                layout,
                "No error analysis available",
                "Complete a pipeline or custom run to calculate missed attacks and false alarms.",
                "Open My CSVs",
                lambda: self.show_page("mydata"),
            )
            return
        error = self.session.error
        operating = self._operating()
        fp = operating.get("FP", error.get("false_alarms", 0)) or 0
        normal_count = int((self.session.y_test == 0).sum()) if self.session.y_test is not None else 0
        tn = operating.get("TN")
        if tn is None:
            tn = normal_count - fp
        fpr = fp / (tn + fp) if (tn + fp) else 0
        error_count, total, rate = self._fusion_error_rate()
        items = [
            ("Attacks missed", self._num(error.get("missed_attacks")), "fusion at tuned threshold", RED),
            ("False alarms", self._num(error.get("false_alarms")), f"{fpr * 100:.1f}% of normal flows", AMBER),
            ("Voting misses", self._num(error.get("majority_missed_attacks")), "3/5 committee", ACCENT_2),
            ("Fusion F1", self._pct(operating.get("f1")), f"threshold {self.session.threshold:.2f}", GREEN),
            ("Test error rate", self._pct(rate, digits=2), f"{error_count:,} of {total:,} rows · FP + FN", RED),
        ]
        layout.addWidget(self._kpi_grid(items, columns=5))
        provenance_card, provenance_body = card(
            wrap,
            "Where these tables come from",
            "saved active-run artifacts versus on-demand calculations",
        )
        provenance_body.addWidget(
            label(
                f"Saved artifacts: {self.session.metrics_dir / 'error_analysis.json'} supplies the error KPIs, vote bands and family rows; "
                f"{self.session.tables_dir / 'error_by_family.csv'} is the matching saved family export; "
                f"{self.session.metrics_dir / 'threshold_tuning.json'} supplies operating points. "
                "The test error rate and charts are calculated on demand from the active session. Failed-flow triage below is also generated on demand, not loaded from a saved table.",
                10,
                MUTED,
                wrap=True,
            )
        )
        layout.addWidget(provenance_card)

        grid = QWidget()
        grid_layout = QGridLayout(grid)
        grid_layout.setContentsMargins(0, 0, 0, 0)
        grid_layout.setSpacing(12)
        grid_layout.setColumnStretch(0, 1)
        grid_layout.setColumnStretch(1, 1)
        family_card, family_body = card(grid, "Missed attacks by family", "saved family table · chart generated on demand")
        family_table = DataTable(["Family", "Test rows", "Attacks", "Missed", "Recall"])
        family_rows = []
        for row in sorted(error.get("by_family", []), key=lambda item: item.get("missed", 0), reverse=True):
            recall = row.get("family_recall")
            family_rows.append([
                TableCell(str(row.get("family", "")), row.get("family", "")),
                TableCell(self._num(row.get("test_support")), row.get("test_support"), align="right"),
                TableCell(self._num(row.get("attacks")), row.get("attacks"), align="right"),
                TableCell(self._num(row.get("missed")), row.get("missed"), RED if row.get("missed", 0) else GREEN, "right"),
                TableCell(self._pct(recall), recall if recall is not None else -1, RED if recall is not None and recall < 0.95 else GREEN, "right"),
            ])
        family_table.set_rows(family_rows)
        family_body.addWidget(family_table)
        self._draw_chart(family_body, "family_errors", height=260)
        grid_layout.addWidget(family_card, 0, 0)

        vote_card, vote_body = card(grid, "Committee agreement", "saved vote bands in error_analysis.json · chart on demand")
        vote_table = DataTable(["Attack votes", "Records", "Missed attacks", "False alarms"])
        vote_rows = []
        for row in error.get("vote_bands", []):
            vote_rows.append([
                TableCell(f"{row.get('votes', 0)}/5", row.get("votes", 0)),
                TableCell(self._num(row.get("records")), row.get("records"), align="right"),
                TableCell(self._num(row.get("missed_attacks")), row.get("missed_attacks"), align="right"),
                TableCell(self._num(row.get("false_alarms")), row.get("false_alarms"), align="right"),
            ])
        vote_table.set_rows(vote_rows)
        vote_body.addWidget(vote_table)
        self._draw_chart(vote_body, "vote_bands", height=260)
        grid_layout.addWidget(vote_card, 0, 1)
        layout.addWidget(grid)

        lower = QWidget()
        lower_layout = QGridLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        lower_layout.setSpacing(12)
        lower_layout.setColumnStretch(0, 2)
        lower_layout.setColumnStretch(1, 1)
        operating_card, operating_body = card(lower, "Operating points", "saved threshold_tuning.json · validation selection, test evaluation")
        operating_table = DataTable(["Point", "Threshold", "Precision", "Recall", "F1", "FP", "FN"])
        operating_rows = []
        for key, values in self.session.tuning.get("test_operating_points", {}).items():
            threshold = key.rsplit("_", 1)[-1]
            point = key.replace("default_", "Default ").replace("tuned_f1_", "Tuned F1 ").replace("safety_first_", "Safety-first ")
            operating_rows.append([
                TableCell(point, point),
                TableCell(f"{float(threshold):.2f}", float(threshold), align="right"),
                TableCell(self._pct(values.get("precision")), values.get("precision"), align="right"),
                TableCell(self._pct(values.get("recall")), values.get("recall"), align="right"),
                TableCell(self._pct(values.get("f1")), values.get("f1"), align="right"),
                TableCell(self._num(values.get("FP")), values.get("FP"), align="right"),
                TableCell(self._num(values.get("FN")), values.get("FN"), align="right"),
            ])
        operating_table.set_rows(operating_rows)
        operating_body.addWidget(operating_table)
        ci = self.session.tuning.get("bootstrap_ci_95", {})
        if ci.get("f1"):
            operating_body.addWidget(label(f"Bootstrap 95% CI — F1 {self._pct(ci['f1'][0])}–{self._pct(ci['f1'][1])}; recall {self._pct(ci['recall'][0])}–{self._pct(ci['recall'][1])}", 10, MUTED, wrap=True))
        lower_layout.addWidget(operating_card, 0, 0)
        read_card, read_body = card(lower, "Analyst read", "what to do next")
        read_body.addWidget(label(self._error_text(error, operating, fpr), 11, TEXT, wrap=True))
        lower_layout.addWidget(read_card, 0, 1)
        layout.addWidget(lower)

        triage_card, triage_body = card(wrap, "Failed-flow triage", "generated on demand from active test rows · not a saved table")
        triage_controls = QWidget()
        triage_layout = QHBoxLayout(triage_controls)
        triage_layout.setContentsMargins(0, 0, 0, 0)
        self.error_kind = QComboBox()
        for text, value in (("All errors", "all"), ("Missed attacks", "missed"), ("False alarms", "false"), ("Majority misses", "majority_missed"), ("Model disagreement", "disagreement")):
            self.error_kind.addItem(text, value)
        triage_layout.addWidget(self.error_kind)
        self.load_error_examples_button = button("Load failed flows", self._load_error_examples, primary=True)
        self.load_error_examples_button.setToolTip("The first load scores the active test set; later loads reuse its cached scores.")
        triage_layout.addWidget(self.load_error_examples_button)
        self.open_error_flow_button = button("Open selected in Analyze Flow", self._open_error_flow, secondary=True)
        self.open_error_flow_button.setEnabled(False)
        triage_layout.addWidget(self.open_error_flow_button)
        triage_layout.addStretch(1)
        triage_body.addWidget(triage_controls)
        self.error_examples_status = label(
            "Choose an error type and load up to 100 actual failed flows. The first load scores the test set; later loads reuse cached scores.",
            10,
            MUTED,
            wrap=True,
        )
        triage_body.addWidget(self.error_examples_status)
        self.error_examples_table = DataTable(["Row", "Family", "Actual", "Fusion", "Majority", "Votes", "Fused score"])
        self.error_examples_table.setMinimumHeight(220)
        self.error_examples_table.itemSelectionChanged.connect(self._error_selection_changed)
        triage_body.addWidget(self.error_examples_table)
        layout.addWidget(triage_card)

    def _error_text(self, error, operating, fpr):
        """Write a concrete, cautious error-analysis recommendation."""
        families = sorted(error.get("by_family", []), key=lambda row: row.get("missed", 0), reverse=True)
        worst = families[0] if families else {}
        rare = [row for row in families if row.get("attacks", 0) and row["attacks"] < 1000]
        rare_text = ""
        if rare:
            rare_text = " Small-support families to review: " + ", ".join(f"{row['family']} ({row.get('missed', 0)}/{row['attacks']})" for row in rare[:3]) + "."
        points = self.session.tuning.get("test_operating_points", {})
        safety = next((values for key, values in points.items() if key.startswith("safety_first_")), None)
        safety_text = ""
        if safety:
            safety_text = f" The safety-first point reaches {self._pct(safety.get('recall'))} recall at {self._pct(safety.get('precision'))} precision."
        recommendation = "Review the failed-flow table and prioritize contested votes for analyst triage."
        if fpr > 0.20:
            recommendation = "False-alarm workload is high; compare the operating points before choosing a deployment threshold."
        if worst.get("missed", 0):
            recommendation = f"Prioritize {worst.get('family')} review: {worst.get('missed', 0)} attacks were missed. " + recommendation
        error_count, total, rate = self._fusion_error_rate()
        rate_text = (
            f" Overall test-set fusion error rate: {self._pct(rate, digits=2)} "
            f"({error_count:,} of {total:,} rows)."
            if rate is not None
            else ""
        )
        return (
            f"At threshold {self.session.threshold:.2f}, fusion misses {error.get('missed_attacks', 0):,} attacks "
            f"and raises {error.get('false_alarms', 0):,} false alarms ({fpr * 100:.1f}% FPR)."
            f"{rate_text}{rare_text}{safety_text} {recommendation}"
        )

    def _load_error_examples(self):
        """Load actual failed rows using the active cached scores."""
        if not self.session._loaded:
            return
        self._error_examples_token += 1
        token = self._error_examples_token
        generation = self._session_generation
        session = self.session
        kind = self.error_kind.currentData()
        self.load_error_examples_button.setEnabled(False)
        self.open_error_flow_button.setEnabled(False)
        self.error_examples_table.set_rows([])
        self.error_examples_status.setText(
            f"Scoring {len(session.test):,} active test rows and loading {kind} errors… "
            "the first pass can take a little while; later loads reuse cached scores."
        )
        self.error_examples_status.setStyleSheet(f"color: {AMBER};")

        def work():
            """Fetch error example rows off the UI thread."""
            try:
                rows = session.error_examples(kind=kind, limit=100)
                self._post(self._show_error_examples, rows, token, generation)
            except Exception as exc:  # noqa: BLE001
                self._post(self._error_examples_error, str(exc), token, generation)

        threading.Thread(target=work, daemon=True).start()

    def _show_error_examples(self, rows, token, generation):
        """Render failed flows and retain a stable positional row mapping."""
        if token != self._error_examples_token or generation != self._session_generation:
            return
        table_rows = []
        positions_by_display_row = {}
        for row in rows:
            positions_by_display_row[int(row["row"])] = int(row.get("position", row["row"] - 1))
            table_rows.append([
                TableCell(str(row["row"]), row["row"], align="right"),
                TableCell(row["family"], row["family"]),
                TableCell(row["actual"], row["actual"], RED if row["actual"] == "attack" else GREEN),
                TableCell(row["fusion"], row["fusion"], RED if row["fusion"] == "attack" else GREEN),
                TableCell(row["majority"], row["majority"], RED if row["majority"] == "attack" else GREEN),
                TableCell(f"{row['votes']}/5", row["votes"], align="center"),
                TableCell(f"{row['fused_score']:.3f}", row["fused_score"], align="right"),
            ])
        self.error_examples_table.set_rows(table_rows)
        for visual_row in range(self.error_examples_table.rowCount()):
            item = self.error_examples_table.item(visual_row, 0)
            if item is None:
                continue
            try:
                display_row = int(item.text().replace(",", ""))
                position = positions_by_display_row.get(display_row, display_row - 1)
            except (TypeError, ValueError):
                continue
            item.setData(Qt.UserRole, position)
        self.error_examples_table.clearSelection()
        self.open_error_flow_button.setEnabled(False)
        if rows:
            self.error_examples_table.selectRow(0)
            self.error_examples_table.setCurrentCell(0, 0)
            self.error_examples_status.setText(
                f"{len(rows)} failed flows loaded · first row selected; sort or choose another row, then open it in Analyze Flow"
            )
        else:
            self.error_examples_status.setText("No failed flows matched this error type.")
        self.error_examples_status.setStyleSheet(f"color: {GREEN if rows else MUTED};")
        self.load_error_examples_button.setEnabled(True)

    def _error_selection_changed(self):
        """Enable opening only when a valid failed-flow row is selected."""
        if not hasattr(self, "error_examples_table"):
            return
        selected = self.error_examples_table.selectionModel().selectedRows()
        row = selected[0].row() if selected else -1
        item = self.error_examples_table.item(row, 0) if row >= 0 else None
        enabled = item is not None and item.data(Qt.UserRole) is not None
        self.open_error_flow_button.setEnabled(enabled)

    def _error_examples_error(self, message, token, generation):
        """Show an error-example loading failure."""
        if token != self._error_examples_token or generation != self._session_generation:
            return
        self.load_error_examples_button.setEnabled(True)
        self.open_error_flow_button.setEnabled(False)
        self.error_examples_status.setText(f"Could not load errors: {message}")
        self.error_examples_status.setStyleSheet(f"color: {RED};")

    def _open_error_flow(self):
        """Open the selected failed flow using its stable positional index."""
        selected = self.error_examples_table.selectionModel().selectedRows()
        row = selected[0].row() if selected else -1
        item = self.error_examples_table.item(row, 0) if row >= 0 else None
        if item is None:
            self.error_examples_status.setText("Select a failed-flow row first, then choose Open selected in Analyze Flow.")
            self.error_examples_status.setStyleSheet(f"color: {AMBER};")
            return
        position = item.data(Qt.UserRole)
        if position is None:
            try:
                position = int(item.text().replace(",", "")) - 1
            except (TypeError, ValueError):
                self.error_examples_status.setText("This row has no valid positional index; reload the failed flows.")
                self.error_examples_status.setStyleSheet(f"color: {RED};")
                return
        position = int(position)
        if not 0 <= position < len(self.session.test):
            self.error_examples_status.setText("The selected row is outside the active test set; reload it after changing data.")
            self.error_examples_status.setStyleSheet(f"color: {RED};")
            return
        self.show_page("analyze")
        self.flow_spin.setValue(position + 1)
        self._show_flow(position)

    # -------------------------------------------------------- explainability --
    def page_explain(self):
        """Build global and per-flow explainability views."""
        wrap, layout = self._page_wrap()
        if not self.session._loaded:
            self._page_empty(
                layout,
                "No model loaded",
                "Train or load the committee before computing explanations.",
                "Open My CSVs",
                lambda: self.show_page("mydata"),
            )
            return
        items = [
            ("Encoded features", self._num(len(self.session.feat_names or [])), "active preprocessor", ACCENT),
            ("Top RF feature", self._top_feature("rf"), "Random Forest importance", GREEN),
            ("Top permutation", self._top_feature("permutation"), "computed on demand", ACCENT_2),
            ("Top LR driver", self._top_feature("lr"), "signed logistic coefficient", AMBER),
        ]
        layout.addWidget(self._kpi_grid(items))
        grid = QWidget()
        grid_layout = QGridLayout(grid)
        grid_layout.setContentsMargins(0, 0, 0, 0)
        grid_layout.setSpacing(12)
        for index, (key, title) in enumerate((("rf_importance", "Random Forest importance"), ("permutation_importance", "Permutation importance"), ("lr_coefficients", "Logistic regression coefficients"))):
            chart_card, chart_body = card(grid, title, "active fitted model / active test rows")
            self._draw_chart(chart_body, key, height=290)
            grid_layout.addWidget(chart_card, 0, index)
            grid_layout.setColumnStretch(index, 1)
        layout.addWidget(grid)

        flow_card, flow_body = card(wrap, "Explain one flow", "local permutation contributions · ground truth shown on selection")
        flow_body.addWidget(
            label(
                "Random row is uniform over the test CSV and does not use the label. "
                "The selected row’s true label and exact committee outcome are shown before explanation.",
                10,
                MUTED,
                wrap=True,
            )
        )
        controls = QWidget()
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.addWidget(button("Random row", self._explain_pick, secondary=True))
        controls_layout.addWidget(label(f"Row (1–{len(self.session.test):,})", 11, TEXT, True))
        initial_position = self._explain_selected_position
        if initial_position is None and self._last_flow:
            initial_position = self._last_flow[0]
        initial_position = initial_position or 0
        self.explain_row_spin = QSpinBox()
        self.explain_row_spin.setRange(1, len(self.session.test))
        self.explain_row_spin.setValue(initial_position + 1)
        self.explain_row_spin.setMinimumWidth(110)
        self.explain_row_spin.setToolTip(f"Enter a one-based test row from 1 to {len(self.session.test)}")
        controls_layout.addWidget(self.explain_row_spin)
        self.explain_page_explain_button = button("Explain selected flow", self._explain_index, primary=True)
        controls_layout.addWidget(self.explain_page_explain_button)
        controls_layout.addWidget(button("Open in Analyze Flow", self._open_explain_flow, secondary=True))
        controls_layout.addStretch(1)
        flow_body.addWidget(controls)
        self.explain_ground_truth = label("Select a row to see ground truth and both committee outcomes.", 10, MUTED, wrap=True)
        flow_body.addWidget(self.explain_ground_truth)
        self.explain_page_status = label("Choose a flow and click Explain selected flow.", 10, MUTED, wrap=True)
        flow_body.addWidget(self.explain_page_status)
        self.explain_page_container = QWidget()
        self.explain_page_layout = QVBoxLayout(self.explain_page_container)
        self.explain_page_layout.setContentsMargins(0, 0, 0, 0)
        flow_body.addWidget(self.explain_page_container)
        self.explain_row_spin.valueChanged.connect(self._explain_row_changed)
        layout.addWidget(flow_card)
        self._select_explain_row(initial_position)

    def _top_feature(self, kind):
        """Return a readable top feature without forcing heavy computation."""
        if kind == "permutation" and not (
            self.session.importance.get("permutation") is not None
            or self.session._permutation is not None
        ):
            return "On demand"
        try:
            series = gui_charts._feature_series(self.session, kind)
            if series is None:
                return "On demand"
            if kind == "lr" and isinstance(series, pd.DataFrame):
                row = series.reindex(series["coef"].abs().sort_values(ascending=False).index).iloc[0]
                return str(row["feature"]).replace("num__", "").replace("cat__", "")
            if len(series):
                return str(series.index[0]).replace("num__", "").replace("cat__", "")
        except Exception:  # noqa: BLE001
            return "On demand"
        return "On demand"

    def _explain_pick(self):
        """Select a uniform random row without running a heavy explanation."""
        position = int(self.rng.randint(len(self.session.test)))
        self.explain_row_spin.blockSignals(True)
        self.explain_row_spin.setValue(position + 1)
        self.explain_row_spin.blockSignals(False)
        self._select_explain_row(position)

    def _explain_row_changed(self, value):
        """Keep ground truth synchronized with the row spin box."""
        self._select_explain_row(value - 1)

    def _select_explain_row(self, position):
        """Select a row and immediately show its truth and exact outcomes."""
        self._explain_page_token += 1
        self._explain_selected_position = position
        _clear_layout(self.explain_page_layout)
        self.explain_page_explain_button.setEnabled(True)
        try:
            result = self.session.classify(position)
        except Exception as exc:  # noqa: BLE001
            self.explain_ground_truth.setText(f"Could not select row {position + 1}: {exc}")
            self.explain_ground_truth.setStyleSheet(f"color: {RED};")
            self.explain_page_status.setText("Choose a valid test row.")
            self.explain_page_status.setStyleSheet(f"color: {RED};")
            return
        truth, majority, fusion, color = self._truth_details(result)
        family = result.get("family") or "Unknown"
        self.explain_ground_truth.setText(
            f"Row {position + 1} · Ground truth: {truth.upper()} · family: {family}\n"
            f"Majority: {majority} · Fusion: {fusion}"
        )
        self.explain_ground_truth.setStyleSheet(f"color: {color};")
        self.explain_page_status.setText("Row selected. Click Explain selected flow to compute local feature contributions.")
        self.explain_page_status.setStyleSheet(f"color: {MUTED};")

    def _open_explain_flow(self):
        """Transfer the selected explainability row to Analyze Flow."""
        position = self.explain_row_spin.value() - 1
        self.show_page("analyze")
        self.flow_spin.setValue(position + 1)
        self._show_flow(position)

    def _explain_index(self):
        """Explain the selected flow row after showing its ground truth."""
        position = self.explain_row_spin.value() - 1
        self._select_explain_row(position)
        self._explain_flow(position)

    def _explain_flow(self, position):
        """Start an on-demand local explanation on the explainability page."""
        if not 0 <= int(position) < len(self.session.test):
            return
        session = self.session
        generation = self._session_generation
        self._explain_page_token += 1
        token = self._explain_page_token
        self.explain_page_explain_button.setEnabled(False)
        self.explain_page_status.setText("Computing permutation contributions…")
        self.explain_page_status.setStyleSheet(f"color: {AMBER};")
        _clear_layout(self.explain_page_layout)

        def work():
            """Compute per-flow explanation features for the results page."""
            try:
                features = session.explain_flow(position, n_repeats=3, background=32)
                self._post(self._show_explain_page, features, position, token, generation)
            except Exception as exc:  # noqa: BLE001
                self._post(self._show_explain_page_error, str(exc), token, generation)

        threading.Thread(target=work, daemon=True).start()

    def _show_explain_page(self, features, position, token, generation):
        """Render local explanations on the explainability page."""
        if (
            token != self._explain_page_token
            or generation != self._session_generation
            or position != self._explain_selected_position
        ):
            return
        self.explain_page_explain_button.setEnabled(True)
        _clear_layout(self.explain_page_layout)
        if not features:
            self.explain_page_status.setText("No feature contributions are available.")
            return
        row = self.session.test.iloc[position]
        truth = "attack" if int(row[TARGET]) == 1 else "normal"
        self.explain_page_layout.addWidget(label(f"Row {position + 1} · true label: {truth} ({row.get('attack_cat', 'Unknown')}) · baseline {features[0]['baseline']:.3f}", 10, TEXT, wrap=True))
        scale = max((abs(item["drop"]) for item in features), default=1.0) or 1.0
        for item in features[:10]:
            feature_row = QWidget()
            feature_layout = QHBoxLayout(feature_row)
            feature_layout.setContentsMargins(0, 0, 0, 0)
            feature_layout.addWidget(label(item["feature"], 10, TEXT, True))
            bar = progress()
            bar.setValue(int(min(abs(item["drop"]) / scale, 1.0) * 1000))
            feature_layout.addWidget(bar, 1)
            feature_layout.addWidget(label(f"{item['drop']:+.3f}", 10, ACCENT if item["drop"] >= 0 else AMBER, True))
            self.explain_page_layout.addWidget(feature_row)
        self.explain_page_status.setText("Approximate local permutation evidence; use it to guide review, not as a causal proof.")
        self.explain_page_status.setStyleSheet(f"color: {GREEN};")

    def _show_explain_page_error(self, message, token, generation):
        """Show an explainability-page failure."""
        if token != self._explain_page_token or generation != self._session_generation:
            return
        self.explain_page_explain_button.setEnabled(True)
        self.explain_page_status.setText(f"Explanation failed: {message}")
        self.explain_page_status.setStyleSheet(f"color: {RED};")

    # -------------------------------------------------------- run pipeline --
    def page_pipeline(self):
        """Build a visual tracker with results retained across navigation."""
        wrap, layout = self._page_wrap()
        frame, body = card(wrap, "Official experiment pipeline", "background worker · persistent results · optional technical log")
        body.addWidget(label("Trains Logistic Regression, k-NN, Linear SVM, Decision Tree and Random Forest; computes 3/5 majority voting, mean-score fusion, validation threshold tuning and explainability.", 11, TEXT, wrap=True))
        self.include_mc = QCheckBox("Include optional 10-class multiclass extension (slower)")
        self.include_mc.setChecked(self._pipeline_state["include_mc"])
        self.include_mc.toggled.connect(self._pipeline_include_changed)
        body.addWidget(self.include_mc)
        actions = QWidget()
        actions_layout = QHBoxLayout(actions)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        self.run_pipeline_button = button("Run official pipeline", self._start_pipeline, primary=True)
        actions_layout.addWidget(self.run_pipeline_button)
        self.clear_pipeline_button = button("Clear displayed run result", self._clear_pipeline_result, secondary=True)
        self.clear_pipeline_button.setToolTip("Clear this page's summary and log only; saved files and the active session are not changed.")
        actions_layout.addWidget(self.clear_pipeline_button)
        actions_layout.addWidget(button("Choose my CSVs instead", lambda: self.show_page("mydata"), secondary=True))
        actions_layout.addWidget(button("Open results folder", lambda: self._open_path(RESULTS), secondary=True))
        actions_layout.addStretch(1)
        body.addWidget(actions)
        self.pipeline_progress = progress()
        self.pipeline_progress.setTextVisible(True)
        body.addWidget(self.pipeline_progress)
        self.pipeline_status = label(self._pipeline_state["status"], 11, self._pipeline_state["color"], wrap=True)
        body.addWidget(self.pipeline_status)
        body.addWidget(label("Run output — pipeline metrics and saved-artifact messages", 10, TEXT, True))
        self.pipeline_log_toggle = QToolButton()
        self.pipeline_log_toggle.setText("Hide run output")
        self.pipeline_log_toggle.setCheckable(True)
        self.pipeline_log_toggle.setChecked(self._pipeline_state["log_visible"])
        self.pipeline_log_toggle.toggled.connect(self._set_pipeline_log_visible)
        body.addWidget(self.pipeline_log_toggle)
        self.pipeline_log = QPlainTextEdit()
        self.pipeline_log.setReadOnly(True)
        self.pipeline_log.setMaximumHeight(220)
        self.pipeline_log.setPlainText("\n".join(self._pipeline_log_lines))
        self.pipeline_log.setVisible(self._pipeline_state["log_visible"])
        body.addWidget(self.pipeline_log)
        layout.addWidget(frame)

        stages_card, stages_body = card(wrap, "Experiment stages", "status updates are retained while you visit other pages")
        stage_host = QWidget()
        stage_grid = QGridLayout(stage_host)
        stage_grid.setContentsMargins(0, 0, 0, 0)
        stage_grid.setSpacing(7)
        self.pipeline_stage_labels = {}
        for index, (key, title) in enumerate(STAGES):
            stage = QFrame(stage_host)
            stage.setObjectName("Inset")
            stage_layout = QHBoxLayout(stage)
            stage_layout.setContentsMargins(9, 6, 9, 6)
            stage_layout.addWidget(label(f"{index + 1:02d}", 10, ACCENT, True))
            stage_layout.addWidget(label(title, 10, TEXT, True), 1)
            status = label("Pending", 9, MUTED, True)
            stage_layout.addWidget(status)
            self.pipeline_stage_labels[key] = status
            stage_grid.addWidget(stage, index // 2, index % 2)
        stage_grid.setColumnStretch(0, 1)
        stage_grid.setColumnStretch(1, 1)
        stages_body.addWidget(stage_host)
        layout.addWidget(stages_card)
        self.pipeline_summary = QWidget()
        self.pipeline_summary_layout = QVBoxLayout(self.pipeline_summary)
        self.pipeline_summary_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.pipeline_summary)
        self._render_pipeline_state()

    def _pipeline_include_changed(self, checked):
        """Remember the option for the next pipeline run."""
        self._pipeline_state["include_mc"] = bool(checked)

    def _set_pipeline_log_visible(self, visible):
        """Retain the pipeline log visibility preference."""
        self._pipeline_state["log_visible"] = bool(visible)
        if not hasattr(self, "pipeline_log"):
            return
        self.pipeline_log_toggle.setText("Hide run output" if visible else "Show run output")
        self.pipeline_log.setVisible(bool(visible))

    def _render_pipeline_state(self):
        """Render retained pipeline status, stages, output and summary."""
        if not hasattr(self, "pipeline_status"):
            return
        state = self._pipeline_state
        busy = state["running"] or self._busy
        self.run_pipeline_button.setEnabled(not busy)
        self.clear_pipeline_button.setEnabled(not busy)
        self.include_mc.setEnabled(not busy)
        self.include_mc.blockSignals(True)
        self.include_mc.setChecked(state["include_mc"])
        self.include_mc.blockSignals(False)
        self.pipeline_progress.setValue(int(state["progress"]))
        self.pipeline_progress.setTextVisible(True)
        self.pipeline_progress.setFormat("%p%")
        self.pipeline_status.setText(state["status"])
        self.pipeline_status.setStyleSheet(f"color: {state['color']};")
        for key, widget in self.pipeline_stage_labels.items():
            status = state["stages"].get(key, "Pending")
            widget.setText(status)
            if status == "Done":
                color = GREEN
            elif status == "Running":
                color = AMBER
            elif status == "Skipped":
                color = ACCENT_2
            elif status == "Failed":
                color = RED
            else:
                color = MUTED
            widget.setStyleSheet(f"color: {color};")
        visible = bool(state["log_visible"])
        self.pipeline_log_toggle.blockSignals(True)
        self.pipeline_log_toggle.setChecked(visible)
        self.pipeline_log_toggle.blockSignals(False)
        self.pipeline_log_toggle.setText("Hide run output" if visible else "Show run output")
        self.pipeline_log.setVisible(visible)
        self.pipeline_log.setPlainText("\n".join(self._pipeline_log_lines))
        _clear_layout(self.pipeline_summary_layout)
        if state["summary"] is None:
            return
        self.pipeline_summary_layout.addWidget(label("Last official pipeline run — headline results", 14, TEXT, True))
        columns = 5 if len(state["summary"]) > 4 else 4
        self.pipeline_summary_layout.addWidget(self._kpi_grid(state["summary"], columns=columns))
        actions = QWidget()
        actions_layout = QHBoxLayout(actions)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.addWidget(button("Open dashboard", lambda: self.show_page("dashboard"), primary=True))
        actions_layout.addWidget(button("Open error analysis", lambda: self.show_page("errors"), secondary=True))
        self.pipeline_summary_layout.addWidget(actions)

    def _append_pipeline_log(self, text, token=None):
        """Append technical output while retaining it across page visits."""
        if token is not None and token != self._job_token:
            return
        if not text or not text.strip():
            return
        line = text.rstrip()
        self._pipeline_log_lines.append(line)
        if self.current == "pipeline" and hasattr(self, "pipeline_log"):
            self._append_text(self.pipeline_log, line)

    def _start_pipeline(self):
        """Start the official pipeline in a worker with visual progress."""
        if self._busy:
            return
        include_multiclass = self.include_mc.isChecked()
        self._busy = True
        self._job_token += 1
        token = self._job_token
        session = Session()
        self._pipeline_log_lines = ["=== official pipeline run ==="]
        self._pipeline_state.update(
            status="Starting official pipeline…",
            color=ACCENT,
            progress=0,
            running=True,
            summary=None,
            stages={key: "Pending" for key, _title in STAGES},
            include_mc=include_multiclass,
        )
        self._render_pipeline_state()
        self._status("Pipeline running", AMBER)

        class QueueWriter:
            def __init__(self, app):
                """File-like object that forwards writes to the GUI worker queue."""
                self.app = app

            def write(self, text):
                """Write redirected stdout text into the GUI log queue."""
                if text and text.strip():
                    self.app._post(self.app._append_pipeline_log, text, token)

            def flush(self):
                """No-op flush to satisfy the file-like interface."""

        def work():
            """Run the full UNSW-NB15 pipeline off the UI thread."""
            def stage(key, name, detail):
                """Report one pipeline stage to the GUI log."""
                self._post(self._pipeline_stage, token, key, name, detail)

            try:
                with contextlib.redirect_stdout(QueueWriter(self)):
                    pipeline.main(progress=stage, include_multiclass=include_multiclass)
                try:
                    session.load_project()
                    load_error = None
                except Exception as exc:  # noqa: BLE001
                    load_error = str(exc)
                self._post(self._finish_pipeline, token, load_error, session)
            except Exception as exc:  # noqa: BLE001
                self._post(self._fail_pipeline, token, f"{exc}\n{traceback.format_exc()}")

        threading.Thread(target=work, daemon=True).start()

    def _pipeline_stage(self, token, key, name, detail):
        """Update retained pipeline state even when another page is visible."""
        if token != self._job_token:
            return
        state = self._pipeline_state
        state["progress"] = int(STAGE_FRACTION.get(key, 0.05) * 1000)
        state["status"] = f"{name} — {detail}"
        state["color"] = ACCENT
        keys = [stage_key for stage_key, _ in STAGES]
        if key in keys:
            index = keys.index(key)
            for previous in keys[:index]:
                if state["stages"].get(previous) != "Skipped":
                    state["stages"][previous] = "Done"
            skipped = key == "multiclass" and (
                not state["include_mc"] or str(detail).strip().lower() == "skipped"
            )
            state["stages"][key] = "Skipped" if skipped else "Running"
        self._append_pipeline_log(f"[{key}] {name}: {detail}", token)
        if self.current == "pipeline" and hasattr(self, "pipeline_status"):
            self._render_pipeline_state()

    def _finish_pipeline(self, token, load_error=None, pipeline_session=None):
        """Finish the pipeline and retain refreshed headline results."""
        if token != self._job_token:
            return
        if not load_error and pipeline_session is not None:
            self.session = pipeline_session
        self._busy = False
        self._append_pipeline_log("=== pipeline complete ===", token)
        state = self._pipeline_state
        state.update(progress=1000, running=False)
        for key, _title in STAGES:
            if not (key == "multiclass" and not state["include_mc"]):
                state["stages"][key] = "Done"
            elif state["stages"].get(key) != "Done":
                state["stages"][key] = "Skipped"
        if load_error:
            state.update(
                status=f"Pipeline complete, but refreshing the active session failed: {load_error}",
                color=AMBER,
                summary=None,
            )
            self._update_source_card()
            self._status("Pipeline complete", AMBER)
            if self.current == "pipeline" and hasattr(self, "pipeline_status"):
                self._render_pipeline_state()
            return
        operating = self._operating()
        error_count, total, rate = self._fusion_error_rate()
        items = [
            ("Fusion F1", self._pct(operating.get("f1")), f"threshold {self.session.threshold:.2f}", GREEN),
            ("Recall", self._pct(operating.get("recall")), "attacks caught", ACCENT),
            ("Precision", self._pct(operating.get("precision")), "alerts that are real", ACCENT_2),
            ("False alarms", self._num(operating.get("FP")), "normal flows flagged", AMBER),
            ("Test error rate", self._pct(rate, digits=2), f"{error_count:,} of {total:,} rows", RED),
        ]
        state.update(
            status="Complete — official results reloaded into the active session.",
            color=GREEN,
            summary=items,
        )
        self._update_source_card()
        self._status("Pipeline complete", GREEN)
        self._session_changed()
        if self.current == "pipeline" and hasattr(self, "pipeline_status"):
            self._render_pipeline_state()

    def _fail_pipeline(self, token, message):
        """Report a pipeline failure and retain the failure output."""
        if token != self._job_token:
            return
        self._busy = False
        self._pipeline_state.update(
            status="Pipeline failed — see the run output for details.",
            color=RED,
            running=False,
            summary=None,
        )
        for key, status in self._pipeline_state["stages"].items():
            if status == "Running":
                self._pipeline_state["stages"][key] = "Failed"
        self._append_pipeline_log(message, token)
        self._status("Pipeline failed", RED)
        if self.current == "pipeline" and hasattr(self, "pipeline_status"):
            self._render_pipeline_state()
            QMessageBox.warning(self, "Pipeline failed", str(message).split("\n")[0])

    def _clear_pipeline_result(self):
        """Clear only the displayed run result, never saved project artifacts."""
        if self._pipeline_state["running"] or self._busy:
            return
        self._pipeline_log_lines = [
            "Displayed run result cleared; saved files and the active session were not changed."
        ]
        self._pipeline_state.update(
            status="Idle — displayed run result cleared; saved files remain in results/.",
            color=MUTED,
            progress=0,
            running=False,
            summary=None,
            stages={key: "Pending" for key, _title in STAGES},
        )
        self._status("Ready" if self.session._loaded else "Idle", GREEN if self.session._loaded else MUTED)
        if self.current == "pipeline" and hasattr(self, "pipeline_status"):
            self._render_pipeline_state()


def main():
    """Launch the Qt desktop application."""
    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    application.setFont(font(11))
    application.setStyleSheet(APP_STYLESHEET)
    window = App()
    window.show()
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
