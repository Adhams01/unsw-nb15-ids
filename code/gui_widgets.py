"""Reusable Qt widgets for the intrusion-detection desktop console.

The application deliberately uses Qt widgets for navigation, tables and
controls. Matplotlib figures are embedded as Qt canvases; no PNG preview is
loaded by the application.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

BG = "#0b1220"
PANEL = "#121c2e"
PANEL_ALT = "#18253a"
PANEL_HOVER = "#213149"
BORDER = "#2a3a52"
TEXT = "#e8eef7"
MUTED = "#9aaac0"
ACCENT = "#5b8cff"
ACCENT_2 = "#a78bfa"
GREEN = "#34d399"
RED = "#fb7185"
AMBER = "#fbbf24"
FONT = "Segoe UI"


APP_STYLESHEET = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-family: {FONT}; font-size: 11px; }}
QMainWindow, QDialog {{ background: {BG}; }}
QFrame#Sidebar {{ background: {PANEL}; border-right: 1px solid {BORDER}; }}
QFrame#Card, QFrame#KpiCard, QFrame#PreviewCard {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px;
}}
QFrame#CardBody, QFrame#Inset, QFrame#PreviewCard {{
    background: {PANEL};
}}
QFrame#Inset {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 8px; }}
QLabel {{ background: transparent; border: none; }}
QLabel#Muted {{ color: {MUTED}; }}
QLabel#Accent {{ color: {ACCENT}; }}
QLabel#Good {{ color: {GREEN}; }}
QLabel#Bad {{ color: {RED}; }}
QLabel#Warning {{ color: {AMBER}; }}
QLabel#Badge {{
    background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 6px;
    padding: 5px 9px; color: {TEXT}; font-weight: 600;
}}
QPushButton {{
    background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 7px; padding: 7px 13px; min-height: 20px;
}}
QPushButton:hover {{ background: {PANEL_HOVER}; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {ACCENT}; color: #ffffff; }}
QPushButton:disabled {{ color: {MUTED}; background: {PANEL}; border-color: {BORDER}; }}
QPushButton#PrimaryButton {{
    background: {ACCENT}; color: #ffffff; border: none; font-weight: 700;
}}
QPushButton#PrimaryButton:hover {{ background: #7397ff; }}
QPushButton#SecondaryButton {{ background: {PANEL_ALT}; }}
QPushButton#NavButton {{
    background: transparent; border: none; text-align: left; padding: 10px 12px;
    color: {MUTED}; border-radius: 8px;
}}
QPushButton#NavButton:hover {{ background: {PANEL_ALT}; color: {TEXT}; }}
QPushButton#NavButton:checked {{ background: #1d3154; color: {ACCENT}; font-weight: 700; }}
QLineEdit, QSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 6px; padding: 6px 8px; selection-background-color: {ACCENT};
}}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{
    background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER};
    selection-background-color: {ACCENT};
}}
QCheckBox {{ color: {TEXT}; spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; }}
QProgressBar {{
    background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 5px;
    text-align: center; color: {TEXT}; min-height: 10px;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QTableWidget {{
    background: {PANEL}; alternate-background-color: {PANEL_ALT}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: 8px; gridline-color: {BORDER};
    selection-background-color: #24456f; selection-color: #ffffff;
}}
QTableWidget::item {{ padding: 5px; border: none; }}
QHeaderView::section {{
    background: #1d2b42; color: {TEXT}; border: none; border-bottom: 1px solid {BORDER};
    padding: 8px; font-weight: 700;
}}
QHeaderView::section:vertical {{ padding: 4px; }}
QScrollBar:vertical {{ background: {PANEL}; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {ACCENT}; }}
QScrollBar:horizontal {{ background: {PANEL}; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: {ACCENT}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; }}
QToolTip {{ background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER}; }}
QGroupBox {{
    color: {TEXT}; border: 1px solid {BORDER}; border-radius: 8px;
    margin-top: 12px; padding-top: 8px; font-weight: 600;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
"""


def font(size=11, bold=False):
    """Return a consistent application font."""
    return QFont(FONT, size, QFont.Bold if bold else QFont.Normal)


def label(text="", size=11, color=TEXT, bold=False, wrap=False, parent=None):
    """Create a label with readable default sizing and optional wrapping."""
    widget = QLabel(str(text), parent)
    widget.setFont(font(size, bold))
    widget.setStyleSheet(f"color: {color}; background: transparent; border: none;")
    widget.setWordWrap(wrap)
    if wrap:
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    return widget


def button(text, command=None, primary=False, secondary=False, parent=None):
    """Create a consistently styled Qt push button."""
    from PySide6.QtWidgets import QPushButton

    widget = QPushButton(str(text), parent)
    widget.setObjectName(
        "PrimaryButton" if primary else "SecondaryButton" if secondary else "Button"
    )
    widget.setCursor(Qt.PointingHandCursor)
    widget.setMinimumHeight(34)
    if command is not None:
        widget.clicked.connect(command)
    return widget


def nav_button(text, command, parent=None):
    """Create a sidebar navigation button."""
    from PySide6.QtWidgets import QPushButton

    widget = QPushButton(str(text), parent)
    widget.setObjectName("NavButton")
    widget.setCheckable(True)
    widget.setCursor(Qt.PointingHandCursor)
    widget.setMinimumHeight(42)
    widget.clicked.connect(command)
    return widget


def card(parent, title, subtitle=""):
    """Return ``(frame, body_layout)`` for a titled panel."""
    frame = QFrame(parent)
    frame.setObjectName("Card")
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(18, 14, 18, 14)
    outer.setSpacing(4)
    outer.addWidget(label(title, 13, TEXT, True))
    if subtitle:
        outer.addWidget(label(subtitle, 10, MUTED, wrap=True))
    body = QFrame(frame)
    body.setObjectName("CardBody")
    body_layout = QVBoxLayout(body)
    body_layout.setContentsMargins(0, 4, 0, 0)
    body_layout.setSpacing(8)
    outer.addWidget(body, 1)
    return frame, body_layout


def kpi(parent, title, value, subtitle="", accent=ACCENT):
    """Create a compact headline metric tile."""
    frame = QFrame(parent)
    frame.setObjectName("KpiCard")
    frame.setMinimumHeight(112)
    frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(15, 12, 15, 12)
    layout.setSpacing(2)
    layout.addWidget(label(title, 10, MUTED, True))
    layout.addWidget(label(value, 23, accent, True))
    if subtitle:
        layout.addWidget(label(subtitle, 9, MUTED, wrap=True))
    return frame


def badge(text, color=TEXT, parent=None):
    """Create a small status badge."""
    widget = label(text, 10, color, True, parent=parent)
    widget.setObjectName("Badge")
    widget.setAlignment(Qt.AlignCenter)
    return widget


def progress(parent=None):
    """Create a themed progress bar."""
    widget = QProgressBar(parent)
    widget.setRange(0, 1000)
    widget.setValue(0)
    widget.setTextVisible(False)
    widget.setMinimumHeight(10)
    return widget


@dataclass
class TableCell:
    """A display value plus the value used for numeric sorting."""

    text: str
    sort_value: Any = None
    color: str | None = None
    align: str = "left"


class SortableTableItem(QTableWidgetItem):
    """Table item that sorts numbers numerically instead of lexically."""

    def __init__(self, cell):
        """Table item carrying an optional numeric sort key."""
        super().__init__(cell.text)
        self.sort_value = cell.sort_value if cell.sort_value is not None else cell.text
        alignment = {
            "left": Qt.AlignLeft | Qt.AlignVCenter,
            "center": Qt.AlignCenter,
            "right": Qt.AlignRight | Qt.AlignVCenter,
        }.get(cell.align, Qt.AlignLeft | Qt.AlignVCenter)
        self.setTextAlignment(alignment)
        if cell.color:
            self.setForeground(QColor(cell.color))

    def __lt__(self, other):
        """Order items by sort key, falling back to text."""
        left = getattr(self, "sort_value", self.text())
        right = getattr(other, "sort_value", other.text())
        try:
            if left is None or right is None:
                return str(left) < str(right)
            if np.isnan(float(left)):
                return False
            if np.isnan(float(right)):
                return True
            return float(left) < float(right)
        except (TypeError, ValueError):
            return str(left).lower() < str(right).lower()


def format_value(value):
    """Format a scalar for a readable result table."""
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "—"
        return f"{float(value):.4f}".rstrip("0").rstrip(".")
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (dict, list, tuple)):
        return str(value)
    return str(value)


class DataTable(QTableWidget):
    """Read-only, sortable Qt table with comfortable row heights."""

    def __init__(self, columns=None, parent=None):
        """Styled results table with consistent headers and row heights."""
        super().__init__(parent)
        self.setObjectName("DataTable")
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setFocusPolicy(Qt.StrongFocus)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(34)
        self.verticalHeader().setMinimumSectionSize(26)
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.horizontalHeader().setMinimumSectionSize(80)
        self.setMinimumHeight(180)
        if columns:
            self.set_columns(columns)

    def set_columns(self, columns):
        """Replace the table schema."""
        self.setSortingEnabled(False)
        self.setColumnCount(len(columns))
        self.setHorizontalHeaderLabels([str(c) for c in columns])
        self.setRowCount(0)

    def set_rows(self, rows, columns=None):
        """Populate rows; values may be scalars or :class:`TableCell`."""
        if columns is not None:
            self.set_columns(columns)
        self.setSortingEnabled(False)
        self.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                cell = value if isinstance(value, TableCell) else TableCell(
                    format_value(value), value
                )
                self.setItem(row_index, column_index, SortableTableItem(cell))
        self.setSortingEnabled(True)
        self.resize_columns()

    def resize_columns(self):
        """Fit columns to content while keeping wide tables scrollable."""
        for column in range(self.columnCount()):
            self.resizeColumnToContents(column)
            width = self.columnWidth(column)
            self.setColumnWidth(column, min(340, max(90, width + 12)))

    def filter_rows(self, text):
        """Hide rows that do not contain the search text."""
        needle = text.strip().lower()
        visible = 0
        for row in range(self.rowCount()):
            matches = not needle or any(
                needle in (self.item(row, column).text().lower() if self.item(row, column) else "")
                for column in range(self.columnCount())
            )
            self.setRowHidden(row, not matches)
            visible += int(matches)
        return visible

    def visible_count(self):
        """Return the number of rows currently visible after filtering."""
        return sum(not self.isRowHidden(row) for row in range(self.rowCount()))


class ChartView(QWidget):
    """Embed a matplotlib figure and its optional Qt navigation toolbar."""

    def __init__(self, figure, parent=None, height=340, toolbar=True):
        """Matplotlib figure widget with optional toolbar and fixed height."""
        super().__init__(parent)
        self.figure = figure
        # Qt resizes the canvas after the figure was laid out for its original size.
        self.figure.set_layout_engine("tight")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setMinimumHeight(height)
        layout.addWidget(self.canvas, 1)
        if toolbar:
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            layout.addWidget(self.toolbar)
        self.canvas.draw_idle()


class ScoreGauge(QWidget):
    """A compact fused-score bar with a visible decision threshold."""

    def __init__(self, parent=None):
        """Small score/threshold slider widget used by the GUI."""
        super().__init__(parent)
        self.score = 0.0
        self.threshold = 0.5
        self.setMinimumHeight(72)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_values(self, score, threshold):
        """Update the gauge values and repaint."""
        self.score = float(score)
        self.threshold = float(threshold)
        self.update()

    def paintEvent(self, _event):
        """Draw the score track, fill and threshold marker."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(8, 12, max(self.width() - 16, 1), 22)
        painter.setPen(QPen(QColor(BORDER), 1))
        painter.setBrush(QColor(PANEL_ALT))
        painter.drawRoundedRect(rect, 6, 6)
        fill_width = rect.width() * min(max(self.score, 0.0), 1.0)
        if fill_width > 0:
            fill = QRectF(rect.x(), rect.y(), fill_width, rect.height())
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(ACCENT if self.score >= self.threshold else GREEN))
            painter.drawRoundedRect(fill, 6, 6)
        threshold_x = rect.x() + rect.width() * min(max(self.threshold, 0.0), 1.0)
        painter.setPen(QPen(QColor(AMBER), 2))
        painter.drawLine(int(threshold_x), 5, int(threshold_x), 42)
        painter.setPen(QColor(TEXT))
        painter.setFont(font(10, True))
        painter.drawText(
            QRectF(8, 42, self.width() - 16, 22),
            Qt.AlignLeft | Qt.AlignVCenter,
            f"Fused score {self.score:.3f}   |   threshold {self.threshold:.2f}",
        )
