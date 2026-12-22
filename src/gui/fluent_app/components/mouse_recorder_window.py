"""Full-screen recorder canvas for Mouse Profiles (``core/mouse_recorder.py``).

The window only *draws* and *drives the timer*: raw mouse reports are captured on their own thread (``RawInputSource``)
into a preallocated buffer, so a slow repaint can never delay a timestamp. The OS pointer is clipped to this window and
hidden; the crosshair on screen is the virtual cursor (raw counts x cursor speed). The clip is released through one
idempotent ``GrabGuard`` on every way out: timer end, ESC, window close, losing the foreground, ``aboutToQuit``, ``atexit``.

``qt_events`` fallback (no raw input): deltas come from Qt mouse moves around a re-centred pointer; the profile says so.
"""
import sys
import time

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QGuiApplication, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QWidget

from core.mouse_profile import EVENT_MOVE
from core.mouse_recorder import (COUNTDOWN, FINISHED, RECORDING, ButtonTracker, FakeCursorGrab, GrabGuard, RawInputSource,
                                 RawMouse, RecorderSession, Win32CursorGrab, push_report)
from core.mouse_targets import theme_for

from ..language_manager import t

_QT_BUTTON_FLAGS = {Qt.MouseButton.LeftButton: (0x1, 0x2), Qt.MouseButton.RightButton: (0x4, 0x8),
                    Qt.MouseButton.MiddleButton: (0x10, 0x20), Qt.MouseButton.BackButton: (0x40, 0x80),
                    Qt.MouseButton.ForwardButton: (0x100, 0x200)}


def _c(hex_or_rgba, alpha=None) -> QColor:
    col = QColor(hex_or_rgba)
    if alpha is not None:
        col.setAlpha(int(alpha))
    return col


class MouseRecorderWindow(QWidget):
    """Emits ``finished(session)`` exactly once, whatever ended the run (timer, ESC, abort, close, focus lost, overflow)."""

    finished = pyqtSignal(object)

    def __init__(self, *, theme, duration_s, px_per_count, screen=None, source=None, grab=None, countdown_s=3.0,
                 clock=None, parent=None):
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setMouseTracking(True)
        self.setWindowTitle(t("mp_recorder_title", "Axiom - Mouse Profile recorder"))
        self._theme = theme_for(theme)
        screen = screen or QGuiApplication.primaryScreen()
        geo = screen.geometry()
        self.setGeometry(geo)
        kw = {"clock": clock} if clock is not None else {}
        self.session = RecorderSession(theme=self._theme.key, duration_s=duration_s, px_per_count=px_per_count,
                                       width=geo.width(), height=geo.height(), countdown_s=countdown_s,
                                       dpr=float(screen.devicePixelRatio()), monitor=str(screen.name()), **kw)
        self._source = source if source is not None else (RawInputSource() if RawInputSource.available() else None)
        if grab is None:
            grab = Win32CursorGrab() if sys.platform == "win32" else FakeCursorGrab()
        self._guard = GrabGuard(grab)
        self._tracker = ButtonTracker()
        self._qt_mode = False
        self._warp_pending = False
        self._emitted = False
        self._began = False
        self.note = ""                              # shown in the HUD (e.g. "cursor not locked")
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self.tick_once)
        self._watch = QTimer(self)                  # releases the clip if the window loses the foreground
        self._watch.setInterval(250)
        self._watch.timeout.connect(self._watchdog)
        self._font_hud = QFont(self.font())
        self._font_hud.setPointSize(12)
        self._font_big = QFont(self.font())
        self._font_big.setPointSize(54)
        self._font_big.setBold(True)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._cleanup)

    # ── lifecycle ──────────────────────────────────────────────────────────────────────────────

    def begin(self):
        """Show the window, start capturing, clip the pointer and start the countdown."""
        if self._began:
            return
        self._began = True
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.show()
        self.activateWindow()
        self.raise_()
        buf = self.session.buffer
        ok = bool(self._source is not None and self._source.start(buf))
        if not ok:
            self._qt_mode = True
            self.session.capture_mode = "qt_events"
            self.note = t("mp_hud_fallback", "Raw input unavailable: lower-quality capture")
        try:
            g = self.mapToGlobal(self.rect().topLeft())
            self._guard.acquire((g.x(), g.y(), g.x() + self.width(), g.y() + self.height()))
        except OSError:
            self.note = (self.note + " | " if self.note else "") + t("mp_hud_unlocked", "cursor not locked")
        if self._qt_mode:
            self._recentre()
        self.session.start()
        self._timer.start()
        self._watch.start()

    def tick_once(self):
        """One UI tick: advance the session, repaint, finish when it ends. (Also called directly by tests.)"""
        st = self.session.tick()
        self.update()
        if st == FINISHED:
            self._finish()

    def _watchdog(self):
        if self.session.state in (COUNTDOWN, RECORDING) and self.isVisible() and not self.isActiveWindow():
            self.session.stop("focus_lost")
            self._finish()

    def _cleanup(self):
        self._timer.stop()
        self._watch.stop()
        try:
            if self._source is not None:
                self._source.stop()
        except Exception:
            pass
        self._guard.release()
        self.unsetCursor()

    def _finish(self):
        if self._emitted:
            return
        self._emitted = True
        if self.session.state != FINISHED:
            self.session.stop("abort")
        self._cleanup()
        self.finished.emit(self.session)
        QTimer.singleShot(0, self.close)

    def closeEvent(self, ev):
        if not self._emitted and self._began:
            self._emitted = True
            self.session.stop("abort")
            self._cleanup()
            self.finished.emit(self.session)
        else:
            self._cleanup()
        app = QApplication.instance()
        if app is not None:
            try:
                app.aboutToQuit.disconnect(self._cleanup)     # one connection per recorder window would pile up
            except (TypeError, RuntimeError):
                pass                                          # not connected (or already gone)
        super().closeEvent(ev)

    # ── input ──────────────────────────────────────────────────────────────────────────────────

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Escape:
            self.session.stop("esc")
            self._finish()
            return
        super().keyPressEvent(ev)

    def _centre_global(self):
        return self.mapToGlobal(self.rect().center())

    def _recentre(self):
        self._warp_pending = True
        QCursor.setPos(self._centre_global())

    def mouseMoveEvent(self, ev):
        if not self._qt_mode or self.session.state not in (COUNTDOWN, RECORDING):
            return
        c = self._centre_global()
        pos = ev.globalPosition().toPoint()
        dx, dy = pos.x() - c.x(), pos.y() - c.y()
        if dx == 0 and dy == 0:
            self._warp_pending = False
            return
        push_report(self.session.buffer, self._tracker, time.perf_counter_ns(), RawMouse(dx, dy, 0, 0, False))
        self._recentre()

    def _qt_button(self, ev, down):
        if not self._qt_mode:
            return
        pair = _QT_BUTTON_FLAGS.get(ev.button())
        if pair:
            push_report(self.session.buffer, self._tracker, time.perf_counter_ns(),
                        RawMouse(0, 0, pair[0] if down else pair[1], 0, False))

    def mousePressEvent(self, ev):
        self._qt_button(ev, True)

    def mouseReleaseEvent(self, ev):
        self._qt_button(ev, False)

    # ── painting ───────────────────────────────────────────────────────────────────────────────

    def paintEvent(self, _ev):
        s, th = self.session, self._theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), _c(th.background))
        if th.grid and th.grid_step > 0:
            p.setPen(QPen(_c(th.grid), 1))
            for x in range(0, self.width(), th.grid_step):
                p.drawLine(x, 0, x, self.height())
            for y in range(0, self.height(), th.grid_step):
                p.drawLine(0, y, self.width(), y)
        self._paint_targets(p)
        self._paint_cursor(p)
        self._paint_hud(p)
        if s.state == COUNTDOWN:
            self._paint_countdown(p)
        p.end()

    def _paint_targets(self, p):
        th = self._theme
        for tg in self.session.field.targets:
            fill = _c(th.target_fill if tg.id % 2 else th.target_alt)
            p.setPen(QPen(_c(th.target_ring), 3))
            p.setBrush(fill)
            p.drawEllipse(QPointF(tg.x, tg.y), tg.radius, tg.radius)
            p.setPen(QPen(_c(th.background, 200), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(tg.x, tg.y), tg.radius * 0.45, tg.radius * 0.45)

    def _paint_cursor(self, p):
        x, y = self.session.cursor
        p.setPen(QPen(QColor(255, 255, 255, 235), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(QPointF(x - 11, y), QPointF(x - 3, y))
        p.drawLine(QPointF(x + 3, y), QPointF(x + 11, y))
        p.drawLine(QPointF(x, y - 11), QPointF(x, y - 3))
        p.drawLine(QPointF(x, y + 3), QPointF(x, y + 11))
        p.setPen(QPen(QColor(0, 0, 0, 140), 1))
        p.drawEllipse(QPointF(x, y), 1.5, 1.5)

    def _paint_hud(self, p):
        s, th = self.session, self._theme
        p.setFont(self._font_hud)
        muted, text = QColor(255, 255, 255, 150), QColor(255, 255, 255, 225)
        p.setPen(text)
        p.drawText(QRectF(24, 14, self.width() / 3, 30), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, th.name)
        secs = max(0, int(round(s.remaining_s)))
        label = f"{secs // 60:d}:{secs % 60:02d}" if s.state != COUNTDOWN else t("mp_hud_get_ready", "Get ready")
        p.drawText(QRectF(self.width() / 3, 14, self.width() / 3, 30),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, label)
        hz = f"{s.live_hz:,.0f} Hz" if s.live_hz > 0 else "-- Hz"
        p.drawText(QRectF(2 * self.width() / 3 - 24, 14, self.width() / 3, 30),
                   Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                   f"{t('mp_hud_hits', 'Hits')} {s.hits}/{s.clicks}   {hz}")
        p.setPen(muted)
        hint = t("mp_hud_esc", "ESC to stop")
        if self.note:
            hint += "   |   " + self.note
        p.drawText(QRectF(24, self.height() - 40, self.width() - 48, 26),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, hint)

    def _paint_countdown(self, p):
        s = self.session
        p.fillRect(self.rect(), QColor(0, 0, 0, 120))
        p.setPen(QColor(255, 255, 255, 240))
        p.setFont(self._font_big)
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, str(max(1, int(s.remaining_s) + 1)))
        p.setFont(self._font_hud)
        p.setPen(QColor(255, 255, 255, 170))
        p.drawText(QRectF(0, self.height() / 2 + 60, self.width(), 30), Qt.AlignmentFlag.AlignHCenter,
                   t("mp_hud_locked", "The mouse is locked to this window. Click the targets. ESC stops early."))

    def mouse_events_in_buffer(self):
        """Number of move events captured so far (tests / status)."""
        b = self.session.buffer
        return int((b.etype[:b.count] == EVENT_MOVE).sum())
