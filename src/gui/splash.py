"""Start-up splash: a small window shown as soon as Qt is available, before the heavy imports.

Self-contained (PyQt6 only, no first-party imports) so it can be created at the very top of ``main.py``.
It shows the current task, the last few completed items (DLL sets, runtime, modules, ...) and a progress bar.
Items come from ``core.startup_timing.detail()``; the task line follows ``startup_timing.mark()`` through
``status_for()``. Disable with ``AXIOM_NO_SPLASH=1``.
"""
from __future__ import annotations

import os

_STAGE_TEXT = {
    "onnxruntime imported": "Loading inference runtime…",
    "nvidia DLL dirs registered": "Preparing GPU libraries…",
    "first-party imports": "Loading modules…",
    "config loaded": "Reading settings…",
    "QApplication created": "Starting interface…",
    "overlay shown": "Preparing overlay…",
    "window module imported": "Building pages…",
    "AxiomWindow built": "Almost ready…",
}
# Marks that count towards the progress bar (in order).
_PROGRESS_STAGES = list(_STAGE_TEXT)
MAX_ITEMS = 7


def status_for(stage: str) -> str:
    """Human text for a ``startup_timing`` stage label (unknown stages keep the previous text: '')."""
    return _STAGE_TEXT.get(stage, "")


def progress_for(stage: str) -> float | None:
    """0..1 progress after ``stage`` completed, or None for a stage that is not a progress step."""
    if stage not in _PROGRESS_STAGES:
        return None
    return (_PROGRESS_STAGES.index(stage) + 1) / len(_PROGRESS_STAGES)


def format_item(name: str, info: str = "", ms: float | None = None) -> str:
    """One list row: ``name  info  (123 ms)`` (time only from 50 ms, like the plan: quiet steps stay quiet)."""
    parts = [name]
    if info:
        parts.append(info)
    row = "  ".join(parts)
    if ms is not None and ms >= 50:
        row += f"  ({ms:.0f} ms)"
    return row


def enabled() -> bool:
    return os.environ.get("AXIOM_NO_SPLASH", "0") != "1"


class Splash:
    W, H = 520, 330

    def __init__(self, version: str, logo_path: str) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QPixmap
        from PyQt6.QtWidgets import QWidget

        self._version = version
        self._logo = QPixmap(logo_path) if logo_path and os.path.exists(logo_path) else QPixmap()
        if not self._logo.isNull():
            self._logo = self._logo.scaled(56, 56, Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
        self._task = "Starting…"
        self._items: list[str] = []
        self._progress = 0.0

        splash = self

        class Window(QWidget):
            def paintEvent(self, _e):       # noqa: N802 - Qt API
                splash._paint(self)

        self._w = Window()
        self._w.setWindowFlags(Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint
                               | Qt.WindowType.WindowStaysOnTopHint)
        self._w.setFixedSize(self.W, self.H)
        self._center()
        self._w.show()
        self._repaint()

    # ── drawing ──────────────────────────────────────────────────────────────
    def _paint(self, widget) -> None:
        from PyQt6.QtCore import Qt, QRectF
        from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter

        w, h = self.W, self.H
        p = QPainter(widget)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, QColor("#1c1840"))
        g.setColorAt(1, QColor("#0e1022"))
        p.fillRect(0, 0, w, h, g)
        p.setPen(QColor("#7c6cf0"))
        p.drawRect(0, 0, w - 1, h - 1)
        if not self._logo.isNull():
            p.drawPixmap(24, 22, self._logo)
        p.setPen(QColor("#ffffff"))
        f = QFont("Segoe UI", 18)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.drawText(92, 22, 300, 34, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "Axiom")
        p.setPen(QColor("#9a9cc0"))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(92, 56, 300, 20, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"v{self._version}")
        # current task
        p.setPen(QColor("#b8baff"))
        p.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        p.drawText(24, 96, w - 48, 22, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._task)
        # completed items (newest last)
        f2 = QFont("Segoe UI", 9)
        p.setFont(f2)
        y = 126
        for row in self._items[-MAX_ITEMS:]:
            p.setPen(QColor("#6fd69a"))
            p.drawText(24, y, 16, 20, Qt.AlignmentFlag.AlignCenter, "✓")
            p.setPen(QColor("#c9cbe8"))
            fm = p.fontMetrics()
            p.drawText(46, y, w - 70, 20, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       fm.elidedText(row, Qt.TextElideMode.ElideRight, w - 70))
            y += 22
        # progress bar
        bar = QRectF(24, h - 26, w - 48, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2a2850"))
        p.drawRoundedRect(bar, 3, 3)
        if self._progress > 0:
            p.setBrush(QColor("#7c6cf0"))
            p.drawRoundedRect(QRectF(bar.x(), bar.y(), bar.width() * min(1.0, self._progress), bar.height()), 3, 3)
        p.end()

    def _center(self) -> None:
        from PyQt6.QtGui import QGuiApplication
        scr = QGuiApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            self._w.move(g.x() + (g.width() - self.W) // 2, g.y() + (g.height() - self.H) // 2)

    def _repaint(self) -> None:
        from PyQt6.QtWidgets import QApplication
        self._w.update()
        QApplication.processEvents()          # repaint now: the main thread is busy importing

    # ── API ──────────────────────────────────────────────────────────────────
    def set_status(self, text: str) -> None:
        if not text:
            return
        self._task = text
        self._repaint()

    def add_item(self, name: str, info: str = "", ms: float | None = None) -> None:
        self._items.append(format_item(name, info, ms))
        del self._items[:-32]
        self._repaint()

    def set_progress(self, fraction: float) -> None:
        self._progress = max(self._progress, float(fraction))

    def hide(self) -> None:
        self._w.hide()

    def finish(self, window=None) -> None:
        self._w.close()
