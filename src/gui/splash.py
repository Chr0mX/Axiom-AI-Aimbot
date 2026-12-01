"""Start-up splash: a small window shown as soon as Qt is available, before the heavy imports.

Self-contained (PyQt6 only, no first-party imports) so it can be created at the very top of ``main.py``.
``Splash.set_status()`` is driven by ``core.startup_timing`` so the text follows the real start-up stages.
Disable with ``AXIOM_NO_SPLASH=1``.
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


def status_for(stage: str) -> str:
    """Human text for a ``startup_timing`` stage label (unknown stages keep the previous text: '')."""
    return _STAGE_TEXT.get(stage, "")


def enabled() -> bool:
    return os.environ.get("AXIOM_NO_SPLASH", "0") != "1"


class Splash:
    def __init__(self, version: str, logo_path: str) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPixmap
        from PyQt6.QtWidgets import QSplashScreen

        w, h = 460, 240
        pm = QPixmap(w, h)
        pm.fill(QColor("#0e1022"))
        p = QPainter(pm)
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, QColor("#1c1840"))
        g.setColorAt(1, QColor("#0e1022"))
        p.fillRect(0, 0, w, h, g)
        p.setPen(QColor("#7c6cf0"))
        p.drawRect(0, 0, w - 1, h - 1)
        logo = QPixmap(logo_path) if logo_path and os.path.exists(logo_path) else QPixmap()
        if not logo.isNull():
            logo = logo.scaled(72, 72, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap(w // 2 - 36, 34, logo)
        p.setPen(QColor("#ffffff"))
        f = QFont("Segoe UI", 18)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.drawText(0, 130, w, 36, Qt.AlignmentFlag.AlignCenter, "Axiom")
        p.setPen(QColor("#9a9cc0"))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(0, 160, w, 20, Qt.AlignmentFlag.AlignCenter, f"v{version}")
        p.end()
        self._s = QSplashScreen(pm, Qt.WindowType.WindowStaysOnTopHint)
        self._text = "Starting…"
        self._s.show()
        self.set_status(self._text)

    def set_status(self, text: str) -> None:
        if not text:
            return
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QColor
        from PyQt6.QtWidgets import QApplication
        self._text = text
        self._s.showMessage(text, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, QColor("#b8baff"))
        QApplication.processEvents()          # repaint now: the main thread is busy importing

    def hide(self) -> None:
        self._s.hide()

    def finish(self, window=None) -> None:
        if window is not None:
            self._s.finish(window)
        else:
            self._s.close()
