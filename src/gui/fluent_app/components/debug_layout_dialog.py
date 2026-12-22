"""Move the Visual Debug text panels (Visuals page -> Visual Debug -> Move Panels).

The in-game overlay is click-through, so it cannot be dragged on; this dialog is a miniature of the screen with the
four panels on it. Drag a panel and the real overlay / preview / Web ESP page follow live (the position is written to
``config.debug_panel_positions`` on every move). Double-click a panel, or press Reset, to send it back to its corner.

The rules (what a position means, how it maps to pixels) are in ``core/debug_layout.py`` and are the same ones every
surface uses, so what is placed here is where it appears.
"""
from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import BodyLabel, PushButton, isDarkTheme

from core import debug_layout
from ..language_manager import t
from ..theme_colors import ThemeColors

# Roughly how big each panel is, as a fraction of the screen. Only used to draw the miniature: positions are
# fractions of the *free* space, so the real panels (whatever size they have) land in the same spot.
NOMINAL = {"readout": (0.26, 0.15), "timing": (0.23, 0.10), "filters": (0.26, 0.06), "legend": (0.30, 0.13)}
# The debug option that has to be on for a panel to show at all.
OPTION_OF = {"readout": "debug_readout", "timing": "debug_timing", "filters": "debug_labels", "legend": "debug_legend"}
TITLES = {
    "readout": ("debug_panel_readout", "Readout"),
    "timing": ("debug_panel_timing", "Timing"),
    "filters": ("debug_panel_filters", "Filters"),
    "legend": ("debug_panel_legend", "Legend"),
}


def panel_rects(layout, canvas_w: float, canvas_h: float, screen_w: float, screen_h: float) -> dict:
    """Miniature rectangles ``{panel: (x, y, w, h)}`` for a layout. Pure, so it is testable without Qt."""
    scale = canvas_w / screen_w if screen_w > 0 else 1.0
    out = {}
    for name in debug_layout.PANELS:
        fw, fh = NOMINAL[name]
        w, h = fw * canvas_w, fh * canvas_h
        x, y = debug_layout.place(layout, name, canvas_w, canvas_h, w, h, margin=debug_layout.MARGIN * scale)
        out[name] = (x, y, w, h)
    return out


class _Canvas(QWidget):
    """The miniature screen. Emits ``layoutChanged(dict)`` (an encoded layout) while a panel is dragged."""
    layoutChanged = pyqtSignal(dict)

    def __init__(self, screen_w: int, screen_h: int, parent=None):
        super().__init__(parent)
        self._sw = max(1, int(screen_w))
        self._sh = max(1, int(screen_h))
        self._layout: dict = {}
        self._enabled = {n: True for n in debug_layout.PANELS}
        self._drag: Optional[tuple] = None     # (panel, grab offset x, grab offset y)
        self.setMinimumSize(420, int(420 * self._sh / self._sw))
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return int(w * self._sh / self._sw)

    def setLayoutData(self, layout) -> None:
        self._layout = debug_layout.encode(layout)
        self.update()

    def setPanelEnabled(self, enabled: dict) -> None:
        self._enabled = {n: bool(enabled.get(n, True)) for n in debug_layout.PANELS}
        self.update()

    def _rects(self) -> dict:
        return panel_rects(self._layout, self.width(), self.height(), self._sw, self._sh)

    def _hit(self, pos: QPointF) -> Optional[str]:
        hit = None
        for name, (x, y, w, h) in self._rects().items():
            if x <= pos.x() <= x + w and y <= pos.y() <= y + h:
                hit = name                      # later panels are drawn on top
        return hit

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        name = self._hit(e.position())
        if name:
            x, y, _w, _h = self._rects()[name]
            self._drag = (name, e.position().x() - x, e.position().y() - y)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e) -> None:
        if self._drag:
            name, ox, oy = self._drag
            _x, _y, w, h = self._rects()[name]
            scale = self.width() / self._sw
            fx, fy = debug_layout.to_fractions(e.position().x() - ox, e.position().y() - oy,
                                               self.width(), self.height(), w, h,
                                               margin=debug_layout.MARGIN * scale)
            self._layout = debug_layout.set_position(self._layout, name, fx, fy)
            self.layoutChanged.emit(dict(self._layout))
            self.update()
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._hit(e.position()) else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, e) -> None:
        if self._drag:
            self._drag = None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._hit(e.position()) else Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, e) -> None:
        name = self._hit(e.position())
        if name and debug_layout.is_custom(self._layout, name):
            self._layout = debug_layout.reset(self._layout, name)
            self.layoutChanged.emit(dict(self._layout))
            self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = isDarkTheme()
        w, h = self.width(), self.height()
        p.setPen(QPen(QColor(255, 255, 255, 70) if dark else QColor(0, 0, 0, 70), 1))
        p.setBrush(QColor(14, 17, 28) if dark else QColor(228, 232, 242))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 8, 8)
        # crosshair / centre reference
        p.setPen(QPen(QColor(255, 255, 255, 40) if dark else QColor(0, 0, 0, 40), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(w / 2, 6), QPointF(w / 2, h - 6))
        p.drawLine(QPointF(6, h / 2), QPointF(w - 6, h / 2))
        accent = ThemeColors.ACCENT.qcolor()
        font = QFont(self.font())
        font.setPointSizeF(max(7.5, self.font().pointSizeF() - 1))
        p.setFont(font)
        for name, (x, y, pw, ph) in self._rects().items():
            on = self._enabled.get(name, True)
            custom = debug_layout.is_custom(self._layout, name)
            fill = QColor(accent)
            fill.setAlpha(120 if on else 36)
            p.setBrush(fill)
            border = QColor(accent)
            border.setAlpha(255 if on else 110)
            p.setPen(QPen(border, 2 if custom else 1, Qt.PenStyle.SolidLine if on else Qt.PenStyle.DashLine))
            p.drawRoundedRect(QRectF(x, y, pw, ph), 5, 5)
            title = t(*TITLES[name])
            if not on:
                title += "  (" + t("debug_panel_off", "off") + ")"
            p.setPen(QColor(255, 255, 255, 235) if dark else QColor(20, 24, 38, 235))
            p.drawText(QRectF(x + 6, y, pw - 12, ph), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, title)
        p.end()


class DebugLayoutDialog(QDialog):
    """Modeless editor: ``DebugLayoutDialog(config, on_changed=None).show()``."""

    def __init__(self, config, parent=None, on_changed: Optional[Callable[[], None]] = None):
        super().__init__(parent)
        self._config = config
        self._on_changed = on_changed
        self.setWindowTitle(t("debug_layout_title", "Move Debug Panels"))
        self.setModal(False)
        sw = int(getattr(config, "width", 1920) or 1920)
        sh = int(getattr(config, "height", 1080) or 1080)
        self.canvas = _Canvas(sw, sh, self)
        self.hint = BodyLabel(t(
            "debug_layout_hint",
            "Drag a panel to move it; the overlay, the preview and the Web ESP page follow. "
            "Double-click a panel to return it to its corner."), self)
        self.hint.setWordWrap(True)
        self.resetBtn = PushButton(t("debug_layout_reset", "Reset Positions"), self)
        self.closeBtn = PushButton(t("debug_layout_close", "Close"), self)

        buttons = QHBoxLayout()
        buttons.addWidget(self.resetBtn)
        buttons.addStretch(1)
        buttons.addWidget(self.closeBtn)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(12)
        lay.addWidget(self.hint)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(buttons)
        self.resize(520, 440)

        self.canvas.layoutChanged.connect(self._onLayoutChanged)
        self.resetBtn.clicked.connect(self._onReset)
        self.closeBtn.clicked.connect(self.close)
        self.refresh()

    def paintEvent(self, _e) -> None:
        # A plain QDialog has no themed background of its own (the labels would be white on light grey).
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(22, 25, 44) if isDarkTheme() else QColor(238, 240, 251))
        p.end()

    def refresh(self) -> None:
        c = self._config
        self.canvas.setLayoutData(getattr(c, "debug_panel_positions", None))
        self.canvas.setPanelEnabled({n: bool(getattr(c, OPTION_OF[n], False)) for n in debug_layout.PANELS})

    def _store(self, layout: dict) -> None:
        self._config.debug_panel_positions = debug_layout.encode(layout)
        if self._on_changed:
            self._on_changed()

    def _onLayoutChanged(self, layout: dict) -> None:
        self._store(layout)

    def _onReset(self) -> None:
        self._store({})
        self.canvas.setLayoutData({})
