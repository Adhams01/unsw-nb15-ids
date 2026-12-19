"""Desktop app for the UNSW-NB15 intrusion-detection project.

Run:  python src/gui.py        (or double-click launch_gui.bat)

Five pages behind a sidebar:
  Overview   headline metrics read live from results/metrics/
  Run        start the pipeline / demo / error analysis / report figures
             and watch the console output
  Demo       classify real test flows with the saved committee
  Results    browse every chart, table and metric the run produced
  Documents  open the report, deck and study files

Only stdlib tkinter + the project's own modules are used, so every line can
be explained at the viva.
"""

import json
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    CHARTS_DIR,
    METRICS_DIR,
    RESULTS,
    ROOT,
)

# ---------------------------------------------------------------- theme ----
BG, PANEL, EDGE = "#0d1420", "#131c2b", "#22304a"
TEXT, MUTED, ACCENT = "#e8eef7", "#8fa3bf", "#3fb1e8"
FONT = "Segoe UI"
PAGES = ["Overview", "Run", "Demo", "Results", "Documents"]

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


class App(tk.Tk):
    """Main window: sidebar navigation + one content page at a time."""

    def __init__(self):
        """Build the window shell: sidebar, page stack, and status bar."""
        super().__init__()
        self.title("UNSW-NB15 Intrusion Detection - Team Masters")
        self.geometry("1180x760")
        self.minsize(980, 640)
        self.configure(bg=BG)
        self._style()
        self._build_chrome()
        self.show_page("Overview")

    # ---------------------------------------------------------- chrome ----
    def _style(self):
        """Flat dark ttk theme so every widget matches the palette."""
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=(FONT, 10))
        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG, foreground=TEXT)
        s.configure("TButton", background=PANEL, foreground=TEXT, padding=6)
        s.map("TButton", background=[("active", EDGE)])

    def _build_chrome(self):
        """Left sidebar + header + page holder."""
        side = tk.Frame(
            self, bg=PANEL, width=200, highlightbackground=EDGE, highlightthickness=1
        )
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(
            side, text="UNSW-NB15", bg=PANEL, fg=TEXT, font=(FONT, 15, "bold")
        ).pack(anchor="w", padx=18, pady=(20, 0))
        tk.Label(
            side, text="Intrusion detection", bg=PANEL, fg=MUTED, font=(FONT, 9)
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
        tk.Label(side, text="Team Masters", bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(
            side="bottom", anchor="w", padx=18, pady=14
        )

        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        head = tk.Frame(main, bg=BG)
        head.pack(fill="x", padx=28, pady=(22, 4))
        self.h_title = tk.Label(head, text="", bg=BG, fg=TEXT, font=(FONT, 18, "bold"))
        self.h_title.pack(anchor="w")
        self.h_sub = tk.Label(head, text="", bg=BG, fg=MUTED, font=(FONT, 10))
        self.h_sub.pack(anchor="w", pady=(2, 0))
        tk.Frame(main, bg=EDGE, height=1).pack(fill="x", padx=28, pady=(12, 16))
        self.page = tk.Frame(main, bg=BG)
        self.page.pack(fill="both", expand=True, padx=28, pady=(0, 20))

    def show_page(self, name):
        """Swap the visible page and highlight the sidebar entry."""
        for child in self.page.winfo_children():
            child.destroy()
        for n, b in self.nav.items():
            b.configure(
                bg="#1a2740" if n == name else PANEL, fg=ACCENT if n == name else TEXT
            )
        self.h_title.configure(text=name)
        self.h_sub.configure(
            text={
                "Overview": "Headline results measured on the held-out test set",
                "Run": "Start pipeline stages and watch the console",
                "Demo": "Classify real test flows with the trained committee",
                "Results": "Every chart, table and metric the run produced",
                "Documents": "Report, deck and study files",
            }[name]
        )
        getattr(self, f"page_{name.lower()}")()

    # -------------------------------------------------------- widgets -----
    def card(self, parent, title, subtitle=None):
        """A bordered panel with an optional heading."""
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

    def open_path(self, path):
        """Open a file/folder with the OS default handler."""
        p = Path(path)
        if p.is_dir():
            subprocess.Popen(["explorer", str(p)])
        elif p.exists():
            subprocess.Popen(["cmd", "/c", "start", "", str(p)])
        else:
            self.status(f"not found: {p.name}")

    def status(self, text):
        """Flash a short message in the header subtitle."""
        self.h_sub.configure(text=text)
        self.after(4000, lambda: self.show_page(self.h_title.cget("text")))

    # -------------------------------------------------------- pages ------
    def page_overview(self):
        """Headline metrics table read from results/metrics/."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        wrap.columnconfigure(0, weight=1)
        wrap.columnconfigure(1, weight=1)

        metrics = load_json(METRICS_DIR / "metrics_summary.json", {})
        tuning = load_json(METRICS_DIR / "threshold_tuning.json", {})
        meta = load_json(METRICS_DIR / "run_metadata.json", {})

        box, body = self.card(wrap, "Binary detection - test set")
        box.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 10))
        cols = ("model", "acc", "prec", "rec", "f1", "auc")
        tv = ttk.Treeview(body, columns=cols, show="headings", height=9)
        for c, h, w in [
            ("model", "Model", 170),
            ("acc", "Acc", 60),
            ("prec", "Prec", 60),
            ("rec", "Recall", 60),
            ("f1", "F1", 60),
            ("auc", "AUC", 60),
        ]:
            tv.heading(c, text=h)
            tv.column(c, width=w, anchor="center" if c != "model" else "w")
        tv.tag_configure("best", background="#1d3a2f")
        for name, m in metrics.items():
            auc = f"{m['roc_auc']:.3f}" if m.get("roc_auc") == m.get("roc_auc") else "-"
            tag = "best" if name == "Score Fusion (avg)" else ""
            tv.insert(
                "",
                "end",
                values=(
                    name,
                    f"{m['accuracy'] * 100:.1f}",
                    f"{m['precision'] * 100:.1f}",
                    f"{m['recall'] * 100:.1f}",
                    f"{m['f1'] * 100:.1f}",
                    auc,
                ),
                tags=(tag,),
            )
        tv.pack(fill="both", expand=True)

        box2, body2 = self.card(wrap, "Recommended operating point")
        box2.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 10))
        thr = tuning.get("recommended_threshold", 0.55)
        op = tuning.get("test_operating_points", {})
        tuned = op.get(f"tuned_f1_{thr:.2f}", {})
        facts = [
            ("Detector", "Score fusion (5-model average)"),
            ("Threshold", f"{thr:.2f}  (chosen on validation, never on test)"),
            ("Test F1", f"{tuned.get('f1', 0) * 100:.1f}%"),
            (
                "Test recall",
                f"{tuned.get('recall', 0) * 100:.1f}%  "
                + f"({tuned.get('FN', '?'):,} attacks missed)",
            ),
            ("Test precision", f"{tuned.get('precision', 0) * 100:.1f}%"),
            ("ROC-AUC", f"{tuned.get('roc_auc', 0):.3f}"),
            (
                "Committee",
                "majority voting recall "
                + f"{metrics.get('Majority Voting (3/5)', {}).get('recall', 0) * 100:.1f}%",
            ),
        ]
        for k, v in facts:
            row = tk.Frame(body2, bg=PANEL)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=k, bg=PANEL, fg=MUTED, width=12, anchor="w").pack(
                side="left"
            )
            tk.Label(row, text=v, bg=PANEL, fg=TEXT, anchor="w").pack(side="left")

        box3, body3 = self.card(
            self.page, "Dataset & run", "UNSW-NB15 official split - seed 42"
        )
        box3.pack(fill="x", pady=(10, 0))
        line = (
            f"train {meta.get('train_rows', '175,341'):,} rows | "
            f"test {meta.get('test_rows', '82,332'):,} rows | "
            f"{meta.get('encoded_feature_count', 194)} encoded features | "
            f"generated {meta.get('generated_at', 'n/a')}"
        )
        tk.Label(body3, text=line, bg=PANEL, fg=TEXT, font=(FONT, 10)).pack(anchor="w")

    def page_run(self):
        """Buttons that launch pipeline stages + live console output."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        box, body = self.card(
            wrap, "Pipeline stages", "Each button runs one script; output appears below"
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
            "Ready. Pick a stage above - the full experiment takes "
            "several minutes (Random Forest + multiclass SVM are slow)."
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

    def page_demo(self):
        """Run the live committee demo on a sample of real test flows."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        box, body = self.card(
            wrap, "Live demo", "5 models vote on real UNSW-NB15 test flows"
        )
        box.pack(fill="x", pady=(0, 10))
        tk.Button(
            body,
            text="Classify 12 random test flows",
            command=self._run_demo,
            bg=ACCENT,
            fg="#FFFFFF",
            relief="flat",
            font=(FONT, 10, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(anchor="w")
        tk.Label(
            body,
            text="Requires the trained committee in results/models/ "
            "(run the full experiment first if missing).",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
            wraplength=900,
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

        box2, body2 = self.card(wrap, "Demo output")
        box2.pack(fill="both", expand=True, pady=(10, 0))
        self.demo_out = tk.Text(
            body2,
            bg="#0a0f18",
            fg="#9fb3c8",
            insertbackground=TEXT,
            relief="flat",
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
        )
        sb = ttk.Scrollbar(body2, command=self.demo_out.yview)
        self.demo_out.configure(yscrollcommand=sb.set)
        self.demo_out.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _dlog(self, text):
        """Append a line to the demo output widget."""
        self.demo_out.configure(state="normal")
        self.demo_out.insert("end", text + "\n")
        self.demo_out.see("end")
        self.demo_out.configure(state="disabled")

    def _run_demo(self):
        """Launch demo.py in a background thread and stream its output."""
        cmd = [sys.executable, str(Path(__file__).parent / "demo.py")]
        self._dlog(f"$ {' '.join(cmd)}\n")

        def worker():
            """Run the demo subprocess and stream stdout to the demo panel."""
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                self.after(0, self._dlog, line.rstrip())
            self.after(0, self._dlog, f"[exit code {proc.wait()}]")

        threading.Thread(target=worker, daemon=True).start()

    def page_results(self):
        """Grid of chart thumbnails; click one to open it full size."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        box, body = self.card(wrap, "Charts", "click a chart to open it")
        box.pack(fill="both", expand=True)
        try:
            from PIL import Image, ImageTk
        except ImportError:
            tk.Label(
                body,
                text="Pillow not installed - open results/charts/ in Explorer instead.",
                bg=PANEL,
                fg=MUTED,
                wraplength=900,
            ).pack(anchor="w")
            return
        inner = tk.Frame(body, bg=PANEL)
        inner.pack(fill="both", expand=True)
        imgs = sorted(CHARTS_DIR.glob("*.png"))
        if not imgs:
            tk.Label(
                inner,
                text="No charts yet - run the full experiment first.",
                bg=PANEL,
                fg=MUTED,
            ).pack(anchor="w")
            return
        thumbs = []
        for i, p in enumerate(imgs):
            im = Image.open(p)
            im.thumbnail((360, 220))
            photo = ImageTk.PhotoImage(im)
            thumbs.append(photo)  # keep a reference or Tk garbage-collects it
            lbl = tk.Label(
                inner, image=photo, bg=PANEL, cursor="hand2", bd=1, relief="solid"
            )
            lbl.grid(row=i // 3, column=i % 3, padx=8, pady=8, sticky="n")
            lbl.bind("<Button-1>", lambda _e, f=p: self.open_path(f))
            tk.Label(
                inner, text=p.stem.replace("_", " "), bg=PANEL, fg=MUTED, font=(FONT, 8)
            ).grid(row=i // 3, column=i % 3, padx=8, pady=(0, 8))
        self._thumb_refs = thumbs

    def page_documents(self):
        """List the deliverable files with open buttons."""
        wrap = tk.Frame(self.page, bg=BG)
        wrap.pack(fill="both", expand=True)
        box, body = self.card(
            wrap, "Documents & presentation", "open or reveal in Explorer"
        )
        box.pack(fill="x", pady=(0, 10))
        for label, path in DOC_FILES:
            row = tk.Frame(body, bg=PANEL)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=label, bg=PANEL, fg=TEXT, width=38, anchor="w").pack(
                side="left"
            )
            state = "found" if Path(path).exists() else "missing"
            tk.Label(
                row,
                text=state,
                bg=PANEL,
                fg="#46c78c" if state == "found" else "#e35d6a",
                width=8,
            ).pack(side="left")
            tk.Button(
                row,
                text="Open",
                relief="flat",
                bg=PANEL,
                fg=ACCENT,
                font=(FONT, 9),
                padx=10,
                command=lambda p=path: self.open_path(p),
            ).pack(side="right")
            tk.Button(
                row,
                text="Folder",
                relief="flat",
                bg=PANEL,
                fg=MUTED,
                font=(FONT, 9),
                padx=8,
                command=lambda f=path: self.open_path(Path(f).parent),
            ).pack(side="right", padx=4)
        tk.Label(
            body,
            text="Submission drafts live in submission/ "
            "(report_draft, slides_draft, AI declaration).",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
            wraplength=900,
            justify="left",
        ).pack(anchor="w", pady=(14, 0))


if __name__ == "__main__":
    App().mainloop()
