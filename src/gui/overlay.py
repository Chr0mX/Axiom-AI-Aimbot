# overlay.py
"""Overlay Module - Draws FOV boxes and detection boxes"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QWidget
from PyQt6.QtGui import QPainter, QColor, QPen, QFont, QFontMetrics, QGuiApplication, QLinearGradient, QBrush
from PyQt6.QtCore import Qt, QTimer, QPointF, QLineF, QRectF
import ctypes

# Pure modules (no Qt/Windows imports): the FOV centre every drawing/in-FOV test here uses, the one aim-point
# formula the real aiming uses, and the overlay's data feed (newest-result drain, paired boxes/confidences,
# non-finite filtering, expiry).
from core.aim_point import calculate_aim_target as _aim_point
from core.anchor_fov import anchor_fov_active, fov_center
from core import debug_layout as _debug_layout
from core import visual_debug as _vd
from core.box_style import crosshair_geometry as _crosshair_geometry, crosshair_key as _crosshair_key
from core.overlay_feed import OverlayFeed, stale_after_s

if TYPE_CHECKING:
    pass

# Import theme color definitions
try:
    from gui.fluent_app.theme_colors import ThemeColors
    HAS_THEME_COLORS = True
except ImportError:
    HAS_THEME_COLORS = False


def _get_calculate_aim_target():
    """The exact aim-point formula the real aiming uses (custom part, adaptive ratio, posture-aware, X/Y
    offsets). It lives in the pure core.aim_point, so no win32 import is needed any more."""
    return _aim_point


_ellipse_intersects_bbox = None


def _get_ellipse_intersects_bbox():
    """Lazily import ai_loop_utils._ellipse_intersects_bbox so the overlay's
    in-FOV test (tracer lines, box-color highlight) matches the real filter
    in ai_loop_utils.filter_boxes_by_fov() exactly, instead of a third
    duplicated copy of the ellipse math. ai_loop_utils.py doesn't actually
    need deferring (its win32api import is itself inside a function — see
    CLAUDE.md), but this module lazy-imports every core.* dependency for
    consistency, matching _get_calculate_aim_target() above."""
    global _ellipse_intersects_bbox
    if _ellipse_intersects_bbox is None:
        from core.ai_loop_utils import _ellipse_intersects_bbox as _fn
        _ellipse_intersects_bbox = _fn
    return _ellipse_intersects_bbox


class OverlayColors:
    """Overlay Color Configuration - Integrated with ThemeColors for unified management"""
    
    @staticmethod
    def get_fov_color() -> QColor:
        """FOV box color"""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_FOV.qcolor()
        return QColor(255, 0, 0, 180)
    
    @staticmethod
    def get_box_color() -> QColor:
        """Detection box color"""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_BOX.qcolor()
        return QColor(0, 255, 0, 200)
    
    @staticmethod
    def get_confidence_text_color() -> QColor:
        """Confidence text color"""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_CONFIDENCE_TEXT.qcolor()
        return QColor(255, 255, 0, 220)
    
    @staticmethod
    def get_detect_range_color() -> QColor:
        """Detection range color"""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_DETECT_RANGE.qcolor()
        return QColor(0, 140, 255, 90)
    
    @staticmethod
    def get_tracer_color() -> QColor:
        """Tracer line color (screen center → target)"""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_TRACER.qcolor()
        return QColor(255, 255, 255, 200)

    @staticmethod
    def get_aim_marker_color() -> QColor:
        """Aim-point X marker color"""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_AIM_MARKER.qcolor()
        return QColor(255, 80, 80, 220)

    @staticmethod
    def get_retention_fov_color() -> QColor:
        """Lock-retention boundary (dashed)"""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_RETENTION_FOV.qcolor()
        return QColor(255, 255, 255, 90)

    @staticmethod
    def get_lock_color(decaying: bool, track_only: bool) -> QColor:
        """Locked-box highlight: amber = decaying, cyan = tracked outside the
        control FOV (not aimed), green = actively locked."""
        if decaying:
            return ThemeColors.OVERLAY_LOCK_DECAYING.qcolor() if HAS_THEME_COLORS else QColor(255, 170, 0, 240)
        if track_only:
            return ThemeColors.OVERLAY_LOCK_TRACK_ONLY.qcolor() if HAS_THEME_COLORS else QColor(0, 200, 255, 240)
        return ThemeColors.OVERLAY_LOCK_AIMING.qcolor() if HAS_THEME_COLORS else QColor(0, 255, 140, 240)

    @staticmethod
    def get_anchor_fov_color() -> QColor:
        """Anchor FOV: anchor point, link line and predicted anchor."""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_ANCHOR_FOV.qcolor()
        return QColor(0, 220, 200, 235)

    @staticmethod
    def get_anchor_fov_lost_color() -> QColor:
        """Anchor FOV while the anchor is lost (hold / return / search)."""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_ANCHOR_FOV_LOST.qcolor()
        return QColor(255, 170, 40, 235)

    @staticmethod
    def get_link_near_color() -> QColor:
        """Target link: the competing detection closer to the crosshair."""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_LINK_NEAR.qcolor()
        return QColor(60, 235, 130, 235)

    @staticmethod
    def get_link_far_color() -> QColor:
        """Target link: the competing detection farther from the crosshair."""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_LINK_FAR.qcolor()
        return QColor(255, 100, 200, 235)

    @staticmethod
    def get_anchor_predicted_color() -> QColor:
        """Anchor Prediction debug overlay: predicted box / centre / arrow / text."""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_ANCHOR_PREDICTED.qcolor()
        return QColor(190, 120, 255, 235)

    @staticmethod
    def get_predicted_aim_marker_color() -> QColor:
        """Locked target's post-prediction/Kalman marker color — distinct
        from get_aim_marker_color() (always the raw, pre-prediction point)."""
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_PREDICTED_AIM_MARKER.qcolor()
        return QColor(80, 210, 255, 230)

    @staticmethod
    def get_stick_ring_color() -> QColor:
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_STICK_RING.qcolor()
        return QColor(255, 255, 255, 140)

    @staticmethod
    def get_stick_deadzone_color() -> QColor:
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_STICK_DEADZONE.qcolor()
        return QColor(255, 200, 0, 170)

    @staticmethod
    def get_stick_dot_color() -> QColor:
        if HAS_THEME_COLORS:
            return ThemeColors.OVERLAY_STICK_DOT.qcolor()
        return QColor(0, 230, 140, 240)


# Predefined box color themes (name → RGBA tuple)
_BOX_THEMES = {
    "default": None,          # uses ThemeColors.OVERLAY_BOX
    "cyan":    (0, 220, 255, 220),
    "red":     (255, 60, 60, 220),
    "yellow":  (255, 210, 0, 220),
    "white":   (255, 255, 255, 200),
    "purple":  (180, 60, 255, 210),
}

class PyQtOverlay(QWidget):
    def __init__(self, boxes_queue, confidences_queue, config):
        super().__init__()
        self.boxes_queue = boxes_queue
        self.confidences_queue = confidences_queue
        self.config = config
        
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        
        self.setGeometry(0, 0, config.width, config.height)
        self.feed = OverlayFeed()
        self._was_active = False       # AimToggle at the last tick: the on->off edge needs one clearing repaint
        self._passive_key = None       # crosshair_key() last painted while Aim Toggle was off
        self._dbg_monitor = None       # visual-debug render timing; exists only while the debug master switch is on

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_overlay)
        
        # 使用與檢測間隔一致的更新頻率
        update_interval_ms = max(int(config.detect_interval * 1000), 16)  # 最小16ms (約60fps)
        self._last_timer_interval_ms = update_interval_ms
        self.timer.start(update_interval_ms)
        
        self.show()
        self.set_click_through()

    @property
    def boxes(self):
        return self.feed.boxes

    @property
    def confidences(self):
        return self.feed.confidences

    def set_click_through(self):
        try:
            hwnd = self.winId().__int__()
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x80000
            WS_EX_TRANSPARENT = 0x20
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        except Exception as e:
            logging.getLogger(__name__).warning("Failed to set mouse click-through: %s", e)

    def update_overlay(self) -> None:
        """Fetch latest detection results from the queue and update display"""
        if getattr(self.config, 'screenshot_method', 'mss') in ('uvc', 'ndi', 'udp'):
            if self.isVisible():
                self.hide()
            return
        if not self.isVisible():
            self.show()

        desired_interval = max(int(self.config.detect_interval * 1000), 16)
        if desired_interval != self._last_timer_interval_ms:
            self.timer.setInterval(desired_interval)
            self._last_timer_interval_ms = desired_interval

        # Newest result of each queue (the old code popped one per tick, so with max_queue_size > 1 it always
        # lagged the producer), boxes and confidences kept as a pair, non-finite boxes dropped, and the boxes
        # expired if the producer stops publishing (AI loop stopped/crashed).
        self.feed.poll(self.boxes_queue, self.confidences_queue)
        self.feed.expire(stale_after_s(getattr(self.config, 'detect_interval', 0.0)))

        # Redraw only while the feature is enabled — but ONE more time on the on->off edge: paintEvent returns
        # without drawing while AimToggle is off, and without a repaint the layered window keeps showing the
        # last frame (boxes, FOV) until something else invalidates it.
        active = bool(self.config.AimToggle)
        if active or self._was_active:
            self.update()
            self._passive_key = _crosshair_key(self.config) if not active else None
        else:
            # Aim Toggle stays off: the only thing on screen is the crosshair, so repaint only when it changes
            # (shown / hidden / moved / resized / recoloured), not every tick.
            key = _crosshair_key(self.config)
            if key != self._passive_key:
                self._passive_key = key
                self.update()
        self._was_active = active

        # Visual debug timing exists only while its master switch is on (nothing is allocated otherwise).
        if _vd.master_on(self.config):
            if self._dbg_monitor is None:
                self._dbg_monitor = _vd.monitor_for("overlay")
        elif self._dbg_monitor is not None:
            self._dbg_monitor = None
            _vd.drop_monitor("overlay")

    def draw_corner_box(self, painter, x1, y1, x2, y2):
        """Draw L-shaped corner brackets scaled to target size."""
        from core.box_style import corner_length
        corner_len = corner_length(self.config, x2 - x1, y2 - y1)

        # Top-left
        painter.drawLine(x1, y1, x1 + corner_len, y1)
        painter.drawLine(x1, y1, x1, y1 + corner_len)
        # Top-right
        painter.drawLine(x2, y1, x2 - corner_len, y1)
        painter.drawLine(x2, y1, x2, y1 + corner_len)
        # Bottom-left
        painter.drawLine(x1, y2, x1 + corner_len, y2)
        painter.drawLine(x1, y2, x1, y2 - corner_len)
        # Bottom-right
        painter.drawLine(x2, y2, x2 - corner_len, y2)
        painter.drawLine(x2, y2, x2, y2 - corner_len)

    def draw_fov_corners(self, painter, cx, cy, fov_w, fov_h=None, corner_length=20):
        """Draw FOV corners

        Draws L-shaped marker lines at the corners of the FOV box rather than a full box.
        This design reduces visual clutter while still clearly indicating the FOV range.

        Args:
            painter: QPainter drawing object
            cx, cy: FOV center coordinates
            fov_w: FOV box width
            fov_h: FOV box height (defaults to fov_w — a square, matching every
                caller before rectangular FOV support was added)
            corner_length: length of corner markers, default 20 pixels
        """
        if fov_h is None:
            fov_h = fov_w
        x1 = cx - fov_w // 2
        y1 = cy - fov_h // 2
        x2 = cx + fov_w // 2
        y2 = cy + fov_h // 2
        
        # Top-left
        painter.drawLine(x1, y1, x1 + corner_length, y1)  # Horizontal
        painter.drawLine(x1, y1, x1, y1 + corner_length)  # Vertical
        
        # Top-right
        painter.drawLine(x2, y1, x2 - corner_length, y1)  # Horizontal
        painter.drawLine(x2, y1, x2, y1 + corner_length)  # Vertical
        
        # Bottom-left
        painter.drawLine(x1, y2, x1 + corner_length, y2)  # Horizontal
        painter.drawLine(x1, y2, x1, y2 - corner_length)  # Vertical
        
        # 右下角
        painter.drawLine(x2, y2, x2 - corner_length, y2)  # 水平線
        painter.drawLine(x2, y2, x2, y2 - corner_length)  # 垂直線

    def draw_tracer_lines(self, painter: QPainter) -> None:
        """Draw lines from screen center to the aim point of each detected box."""
        if not self.boxes:
            return
        cx = int(self.config.crosshairX)
        cy = int(self.config.crosshairY)
        # Line start: the crosshair, or the bottom-center of the screen. The in-FOV test below
        # always uses the crosshair, so the origin only changes where the line is drawn from.
        if getattr(self.config, 'tracer_from_bottom', False):
            ox, oy = self.width() // 2, self.height() - 1
        else:
            ox, oy = cx, cy
        tracer_color = OverlayColors.get_tracer_color()
        from core.box_style import tracer_thickness
        pen = QPen(tracer_color, tracer_thickness(self.config), Qt.PenStyle.SolidLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # fov_effective_size/_height (not fov_size/fov_height) — reflect any
        # live shrink from "Reduce FOV on Active Target" so the tracer's
        # in/out-FOV test matches what target selection actually used this
        # frame. Fall back to the static fields for a config predating them.
        fov_half_x = float(getattr(self.config, 'fov_effective_size', self.config.fov_size)) / 2.0
        fov_half_y = float(getattr(self.config, 'fov_effective_height', getattr(self.config, 'fov_height', self.config.fov_size))) / 2.0
        use_circle = getattr(self.config, 'fov_circle_filter_enabled', False)
        aim_part     = str(getattr(self.config, 'aim_part', 'head'))
        head_h_ratio = float(getattr(self.config, 'head_height_ratio', 0.26))
        calc_target = _get_calculate_aim_target()
        ellipse_intersects_bbox = _get_ellipse_intersects_bbox() if use_circle else None
        # The FOV may be centred away from the crosshair (Anchor FOV); the in-FOV
        # test uses the FOV's own centre, the line still starts at the crosshair.
        fcx, fcy = fov_center(self.config)
        for box in self.boxes:
            bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            # Same in/out-of-FOV test the box-color pass uses, so the tracer
            # respects fov_circle_filter_enabled instead of a hardcoded square test.
            if use_circle:
                in_fov = ellipse_intersects_bbox(fcx, fcy, fov_half_x, fov_half_y, bx1, by1, bx2, by2)
            else:
                in_fov = (bx1 < fcx + fov_half_x and bx2 > fcx - fov_half_x and
                          by1 < fcy + fov_half_y and by2 > fcy - fov_half_y)
            if not in_fov:
                continue
            bx, by = calc_target(list(box), aim_part, head_h_ratio, self.config)
            painter.drawLine(ox, oy, int(bx), int(by))

    def paintEvent(self, event):
        # Timed as the 'qt_paint' pipeline stage (only frames that actually draw), to see whether the Qt main
        # thread's Python painting holds the GIL long enough to stall the inference threads.
        if (getattr(self.config, 'screenshot_method', 'mss') in ('uvc', 'ndi', 'udp')
                or not self.config.AimToggle):
            return self._paintImpl(event)
        from core import pipeline_stats as _ps
        t0 = time.perf_counter()
        self._paintImpl(event)
        dt = time.perf_counter() - t0
        _ps.add('qt_paint', dt)
        if self._dbg_monitor is not None:
            self._dbg_monitor.tick(dt, t0, self.feed.updates)

    def _paintImpl(self, event):
        if getattr(self.config, 'screenshot_method', 'mss') in ('uvc', 'ndi', 'udp'):
            return
        if not self.config.AimToggle:
            # Aim Toggle off: nothing about aiming is drawn (no boxes, FOV, markers), but the crosshair is a plain
            # reference and stays visible — it used to vanish the moment the toggle key was pressed.
            if getattr(self.config, 'show_crosshair', False):
                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                self._draw_crosshair(painter)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # 讀取顯示設置
        show_fov = getattr(self.config, 'show_fov', True)
        show_boxes = getattr(self.config, 'show_boxes', True)
        show_detect_range = getattr(self.config, 'show_detect_range', False)

        # 繪製 AI 偵測範圍（使用主題顏色）
        if show_detect_range:
            # The region the detector really crops (calculate_detection_region, the same call ai_loop makes):
            # clipped to the screen edge when the crosshair sits near one (fov_follow_mouse), instead of a full-size
            # square re-derived here that ran off-screen while the real crop did not.
            from core.ai_loop_utils import calculate_detection_region
            reg = calculate_detection_region(self.config, int(self.config.crosshairX), int(self.config.crosshairY))
            detect_range_color = OverlayColors.get_detect_range_color()
            from core.box_style import detect_range_thickness
            pen_range = QPen(detect_range_color, detect_range_thickness(self.config))
            painter.setPen(pen_range)
            if reg['width'] > 0 and reg['height'] > 0:
                # Always a rectangle: the detector crops a square whatever the FOV shape is (the FOV itself can
                # still be an ellipse/circle — that is drawn above and used for target selection).
                painter.drawRect(reg['left'], reg['top'], reg['width'], reg['height'])

        # 繪製 FOV 框（只顯示四角）- 使用主題顏色
        if show_fov:
            # Live effective size — visually shrinks with "Reduce FOV on
            # Active Target" instead of always drawing the static configured
            # size.
            fov_w = int(getattr(self.config, 'fov_effective_size', self.config.fov_size))
            fov_h = int(getattr(self.config, 'fov_effective_height', getattr(self.config, 'fov_height', fov_w)))
            # Centre = the Anchor FOV controller's real centre in that mode (else the crosshair).
            cx, cy = (int(round(v)) for v in fov_center(self.config))
            fov_color = OverlayColors.get_fov_color()
            _afov_lost = bool(getattr(self.config, 'afov_active', False)
                              and getattr(self.config, 'afov_lost', False)
                              and anchor_fov_active(self.config))
            if _afov_lost:
                fov_color = OverlayColors.get_anchor_fov_lost_color()
            from core.box_style import fov_thickness
            pen = QPen(fov_color, fov_thickness(self.config),
                       Qt.PenStyle.DashLine if _afov_lost else Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            if getattr(self.config, 'fov_circle_filter_enabled', False):
                # QPainter.drawEllipse(x, y, w, h) already draws a circle when
                # w == h, so this needs no square-vs-ellipse branch of its own.
                painter.drawEllipse(cx - fov_w // 2, cy - fov_h // 2, fov_w, fov_h)
            else:
                self.draw_fov_corners(painter, cx, cy, fov_w, fov_h)

        # Lock-retention boundary: where a locked target is still tracked (not
        # aimed at) after the FOV shrinks past it. Only while retention is in
        # effect; dashed so it reads as a boundary, cyan-tinted track-only.
        if show_fov:
            from core.ai_loop_utils import active_retention_fov
            _ret = active_retention_fov(self.config)
            if _ret is not None:
                rw, rh = _ret
                cx, cy = self.config.crosshairX, self.config.crosshairY
                _track_only = bool(getattr(self.config, 'lock_track_only', False))
                pen_ret = QPen(OverlayColors.get_lock_color(False, True) if _track_only
                               else OverlayColors.get_retention_fov_color(), 1, Qt.PenStyle.DashLine)
                painter.setPen(pen_ret)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                if getattr(self.config, 'fov_circle_filter_enabled', False):
                    painter.drawEllipse(int(cx - rw // 2), int(cy - rh // 2), int(rw), int(rh))
                else:
                    painter.drawRect(int(cx - rw // 2), int(cy - rh // 2), int(rw), int(rh))

        # 繪製檢測框和置信度 - 使用主題顏色
        if show_boxes and self.boxes:
            theme_key = str(getattr(self.config, 'box_color_theme', 'default')).lower()
            theme_rgba = _BOX_THEMES.get(theme_key)
            if theme_rgba is not None:
                box_color = QColor(*theme_rgba)
            else:
                box_color = OverlayColors.get_box_color()

            # Chroma: compute a shared hue for all in-FOV boxes this frame
            speed = float(getattr(self.config, 'chroma_box_speed', 1.0))
            use_chroma = speed > 0
            hue = (time.monotonic() * speed * 60.0) % 360.0 if use_chroma else 0.0
            chroma_color = QColor.fromHsvF(hue / 360.0, 1.0, 1.0)
            chroma_color.setAlpha(220)

            # FOV boundary values for per-box in/out test — fov_effective_size/
            # _height so box coloring matches the FOV actually used for
            # target selection this frame (see draw_tracer_lines's identical
            # comment).
            use_circle = getattr(self.config, 'fov_circle_filter_enabled', False)
            fov_half_x = float(getattr(self.config, 'fov_effective_size', self.config.fov_size)) / 2.0
            fov_half_y = float(getattr(self.config, 'fov_effective_height', getattr(self.config, 'fov_height', self.config.fov_size))) / 2.0
            ox, oy = fov_center(self.config)
            ellipse_intersects_bbox = _get_ellipse_intersects_bbox() if use_circle else None

            show_confidence = self.config.show_confidence
            if show_confidence:
                confidence_color = OverlayColors.get_confidence_text_color()
                pen_text = QPen(confidence_color, 1)
                font = QFont('Arial', 9, QFont.Weight.Bold)
                painter.setFont(font)

            aim_part        = str(getattr(self.config, 'aim_part', 'head'))
            head_h_ratio    = float(getattr(self.config, 'head_height_ratio', 0.26))
            aim_x_color     = OverlayColors.get_aim_marker_color()
            pen_aim_x       = QPen(aim_x_color, 1)
            calc_target     = _get_calculate_aim_target()
            from core.box_style import box_thickness

            for i, box in enumerate(self.boxes):
                x1, y1, x2, y2 = map(int, box)           # finite by construction (OverlayFeed.sanitize)
                conf = float(self.confidences[i]) if i < len(self.confidences) else 0.5
                # Auto: 1-3 px by confidence; or the fixed box_line_thickness.
                thickness = box_thickness(self.config, conf)

                # Determine if this box intersects the FOV region
                bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                if use_circle:
                    in_fov = ellipse_intersects_bbox(ox, oy, fov_half_x, fov_half_y, bx1, by1, bx2, by2)
                else:
                    in_fov = (bx1 < ox + fov_half_x and bx2 > ox - fov_half_x and
                              by1 < oy + fov_half_y and by2 > oy - fov_half_y)

                painter.setPen(QPen((chroma_color if in_fov else box_color) if use_chroma else box_color, thickness))
                if getattr(self.config, 'box_full_rect', False):
                    painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                else:
                    self.draw_corner_box(painter, x1, y1, x2, y2)

                if show_confidence and i < len(self.confidences):
                    painter.setPen(pen_text)
                    # Above the box, or just inside its top edge when the box touches the top of the screen
                    # (the label used to be clipped for any box within 15 px of the top).
                    painter.drawText(x1 - 20, y1 - 15 if y1 >= 27 else y1 + 14, f"{conf:.0%}")

                # Draw X at the inferred head / aim point
                box_w = x2 - x1
                # From the float box, like the tracer and the real aim: the int-truncated box moved this marker up
                # to 1 px away from where the aim (and the tracer line) actually go.
                tx, ty = calc_target(list(box), aim_part, head_h_ratio, self.config)
                tx, ty = int(round(tx)), int(round(ty))
                r = max(3, min(6, box_w // 8))   # arm length scales with box width
                painter.setPen(pen_aim_x)
                painter.drawLine(tx - r, ty - r, tx + r, ty + r)
                painter.drawLine(tx + r, ty - r, tx - r, ty + r)

        # Locked-box highlight (same states as the Web ESP overlay).
        _lb = getattr(self.config, 'display_locked_box', None)
        if show_boxes and _lb:
            try:
                lx1, ly1, lx2, ly2 = (int(v) for v in _lb[:4])
            except (TypeError, ValueError, OverflowError):      # also int(nan) / int(inf)
                lx1 = None
            if lx1 is not None:
                _decaying = bool(getattr(self.config, 'display_locked_box_is_decaying', False))
                _track_only = bool(getattr(self.config, 'lock_track_only', False))
                from core.box_style import box_thickness
                lock_pen = QPen(OverlayColors.get_lock_color(_decaying, _track_only),
                                max(2, box_thickness(self.config, float(getattr(self.config, 'min_confidence', 0.5)))),
                                Qt.PenStyle.DashLine if (_track_only and not _decaying) else Qt.PenStyle.SolidLine)
                painter.setPen(lock_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(lx1, ly1, lx2 - lx1, ly2 - ly1)

        # Predicted aim-point marker — the locked target's point AFTER
        # cam-drift compensation and prediction_enabled/kalman_enabled
        # smoothing (published by ai_aiming.process_aiming(), since overlay.py
        # has no access to that frame's Kalman/VelocityPredictor state).
        # Drawn as a hollow circle (not an X) specifically so it's never
        # confused with the always-raw per-box X markers above, even where
        # the two nearly coincide. Only ever active while a lock exists and
        # at least one of prediction_enabled/kalman_enabled is on; with both
        # off, the predicted point equals the raw one exactly, so
        # aim_prediction_active stays False and nothing extra is drawn.
        if (getattr(self.config, 'show_aim_prediction_marker', True)
                and getattr(self.config, 'aim_prediction_active', False)):
            try:
                px = int(getattr(self.config, 'aim_predicted_x', 0.0))
                py = int(getattr(self.config, 'aim_predicted_y', 0.0))
            except (TypeError, ValueError, OverflowError):      # a non-finite prediction must not abort paint
                px = py = None
            if px is not None:
                pred_color = OverlayColors.get_predicted_aim_marker_color()
                from core.box_style import aim_marker_thickness
                painter.setPen(QPen(pred_color, aim_marker_thickness(self.config)))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(px - 7, py - 7, 14, 14)

        self._draw_anchor_fov(painter)
        self._draw_anchor_debug(painter)
        self._draw_target_link(painter)

        # 繪製追蹤線（從螢幕中心到目標）
        if getattr(self.config, 'show_tracer_line', False):
            self.draw_tracer_lines(painter)

        # 繪製自訂準心
        self._draw_crosshair(painter)

        self._draw_stick_gauge(painter)

        # Optional, read-only visual debugging: one options() call, nothing else runs while it is off.
        dbg = _vd.options(self.config)
        if dbg is not None:
            self._draw_debug(painter, dbg)

    # ── visual debug (core/visual_debug.py): the ops are built there; this only draws them ──────────────────────
    def _debug_surface(self) -> "_vd.SurfaceInfo":
        """This window's RAW pixel geometry (nothing from config) for the debug readout."""
        screens = []
        for scr in QGuiApplication.screens():
            g = scr.geometry()
            screens.append((g.x(), g.y(), g.width(), g.height(), float(scr.devicePixelRatio())))
        os_scale = None
        try:                                    # the OS's real display scale for this window (Qt scaling is off)
            os_scale = ctypes.windll.user32.GetDpiForWindow(int(self.winId())) / 96.0
        except Exception:                       # noqa: BLE001 - non-Windows / old Windows: unknown
            pass
        return _vd.SurfaceInfo(
            kind="overlay", view_w=self.width(), view_h=self.height(), dpr=float(self.devicePixelRatioF()),
            os_dpi_scale=os_scale, window=(self.x(), self.y(), self.width(), self.height()), screens=screens)

    def _draw_debug(self, painter: QPainter, opts) -> None:
        surface = self._debug_surface()
        _vd.note_surface(surface)
        mon, feed = self._dbg_monitor, self.feed
        counters = {"stale": 0, "dropped": feed.dropped_boxes, "torn": feed.torn_holds, "expired": feed.expired,
                    "queue_depth": "%d/%d" % (self.boxes_queue.qsize(), self.confidences_queue.qsize())}
        frame = _vd.build(self.config, opts, surface, self.boxes, self.confidences, monitor=mon, counters=counters)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        pens = {}

        def pen_for(style):
            p = pens.get(style)
            if p is None:
                (_r, _g, _b), width, dash = _vd.STYLES.get(style, _vd.STYLES["text"])
                p = QPen(QColor(*_vd.rgba(style, opts.opacity)), width)
                p.setStyle({"dash": Qt.PenStyle.DashLine, "dot": Qt.PenStyle.DotLine}.get(dash, Qt.PenStyle.SolidLine))
                pens[style] = p
            return p

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setFont(QFont('Consolas', 8))
        for op in frame.ops:
            kind, style = op[0], op[-1]
            painter.setPen(pen_for(style))
            if kind == "line":
                painter.drawLine(QLineF(op[1], op[2], op[3], op[4]))
            elif kind == "rect":
                painter.drawRect(QRectF(op[1], op[2], op[3], op[4]))
            elif kind == "ellipse":
                painter.drawEllipse(QRectF(op[1], op[2], op[3], op[4]))
            elif kind == "cross":
                x, y, r = op[1], op[2], op[3]
                painter.drawLine(QLineF(x - r, y, x + r, y))
                painter.drawLine(QLineF(x, y - r, x, y + r))
            elif kind == "dot":
                painter.setBrush(QColor(*_vd.rgba(style, opts.opacity)))
                painter.drawEllipse(QPointF(op[1], op[2]), float(op[3]), float(op[3]))
                painter.setBrush(Qt.BrushStyle.NoBrush)
            elif kind == "text":
                painter.drawText(QPointF(op[1], op[2]), op[3])
        # Text panels in the corners, on a translucent plate so they stay readable over any game.
        fm = QFontMetrics(painter.font())
        lh = fm.height() + 1
        W, H = self.width(), self.height()
        layout = _debug_layout.sanitize(getattr(self.config, 'debug_panel_positions', None))
        for anchor, lines in frame.panels.items():
            if not lines:
                continue
            pw = max(fm.horizontalAdvance(t) for t, _s in lines) + 12
            ph = lh * len(lines) + 8
            px, py = _debug_layout.place(layout, _debug_layout.PANEL_OF_ANCHOR.get(anchor, "readout"), W, H, pw, ph)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, int(170 * opts.opacity)))
            painter.drawRoundedRect(QRectF(px, py, pw, ph), 4, 4)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            ty = py + 4 + fm.ascent()
            for text, style in lines:
                painter.setPen(QColor(*_vd.rgba(style, max(opts.opacity, 0.55))))
                painter.drawText(QPointF(px + 6, ty), text)
                ty += lh
        painter.restore()

    def _draw_anchor_fov(self, painter: QPainter) -> None:
        """Anchor FOV markers, straight from the controller's published state: the
        anchor point, a line from the FOV centre to it, the predicted anchor (only
        while prediction is on) and a status label. Lost -> amber, with the
        behaviour shown (HOLD / RETURN / SEARCH)."""
        cfg = self.config
        if not (getattr(cfg, 'show_fov', True) and getattr(cfg, 'afov_active', False)
                and anchor_fov_active(cfg)):
            return
        fcx, fcy = fov_center(cfg)
        lost = bool(getattr(cfg, 'afov_lost', False))
        color = OverlayColors.get_anchor_fov_lost_color() if lost else OverlayColors.get_anchor_fov_color()
        ax, ay = float(getattr(cfg, 'afov_anchor_x', fcx)), float(getattr(cfg, 'afov_anchor_y', fcy))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if not lost:
            painter.setPen(QPen(color, 1, Qt.PenStyle.DotLine))
            painter.drawLine(int(fcx), int(fcy), int(ax), int(ay))        # anchor <-> FOV centre
            painter.setPen(QPen(color, 2))
            painter.setBrush(color)
            painter.drawEllipse(int(ax) - 4, int(ay) - 4, 8, 8)          # the anchor point
            painter.setBrush(Qt.BrushStyle.NoBrush)
        else:
            painter.setPen(QPen(color, 1))
            painter.drawLine(int(fcx) - 6, int(fcy), int(fcx) + 6, int(fcy))
            painter.drawLine(int(fcx), int(fcy) - 6, int(fcx), int(fcy) + 6)
            names = ('', 'LOST', 'LOST · HOLD', 'LOST · RETURN', 'LOST · SEARCH')
            ph = int(getattr(cfg, 'afov_phase', 1))
            painter.drawText(int(fcx) + 8, int(fcy) - 8, names[ph] if 0 <= ph < len(names) else 'LOST')

    def _draw_target_link(self, painter: QPainter) -> None:
        """Connecting line between the two competing detections (core/target_relations.py), straight
        from the published ``config.target_link``: a near->far colour gradient, a filled dot on the near
        aim point and a ring on the far one. The tracer lines are untouched; this is only a picture of
        the relationship, never a targeting reference."""
        cfg = self.config
        link = getattr(cfg, 'target_link', None)
        if not (getattr(cfg, 'show_target_link', False) and link):
            return
        nx, ny, fx, fy = (float(v) for v in link)
        near, far = OverlayColors.get_link_near_color(), OverlayColors.get_link_far_color()
        grad = QLinearGradient(nx, ny, fx, fy)
        grad.setColorAt(0.0, near)
        grad.setColorAt(1.0, far)
        painter.setPen(QPen(QBrush(grad), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(int(nx), int(ny), int(fx), int(fy))
        painter.setPen(QPen(near, 2))
        painter.setBrush(near)
        painter.drawEllipse(int(nx) - 4, int(ny) - 4, 8, 8)               # near: filled
        painter.setPen(QPen(far, 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(int(fx) - 5, int(fy) - 5, 10, 10)             # far: ring

    def _draw_anchor_debug(self, painter: QPainter) -> None:
        """Anchor Prediction debug overlay. The actual box is the one already
        drawn above; this adds the predicted box (dashed), a dot on the current
        centre, a cross on the predicted centre, a velocity arrow and
        "v=… px/s  conf%". The snapshot is only published while
        show_anchor_debug is on (ai_loop_utils.anchor_on_match)."""
        cfg = self.config
        snap = getattr(cfg, 'anchor_debug', None)
        if not snap or not getattr(cfg, 'show_anchor_debug', False):
            return
        import math
        from core.box_style import aim_marker_thickness
        x1, y1, x2, y2, px1, py1, px2, py2, cx, cy, pcx, pcy, vx, vy, conf = snap
        color = OverlayColors.get_anchor_predicted_color()
        width = max(1, aim_marker_thickness(cfg) - 1)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, width, Qt.PenStyle.DashLine))
        painter.drawRect(int(px1), int(py1), int(px2 - px1), int(py2 - py1))
        actual = OverlayColors.get_aim_marker_color()
        painter.setPen(QPen(actual, 1))
        painter.setBrush(actual)
        painter.drawEllipse(int(cx) - 3, int(cy) - 3, 6, 6)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, width))
        painter.drawLine(int(pcx) - 5, int(pcy), int(pcx) + 5, int(pcy))
        painter.drawLine(int(pcx), int(pcy) - 5, int(pcx), int(pcy) + 5)
        speed = math.hypot(vx, vy)
        if speed >= 20.0:                                  # direction arrow: ~0.1 s of travel, 12-60 px long
            ln = max(12.0, min(60.0, speed * 0.1))
            ux, uy = vx / speed, vy / speed
            ex, ey = cx + ux * ln, cy + uy * ln
            painter.drawLine(int(cx), int(cy), int(ex), int(ey))
            for sgn in (1.0, -1.0):                        # arrow head
                ang = math.atan2(uy, ux) + math.pi + sgn * 0.5
                painter.drawLine(int(ex), int(ey), int(ex + 8 * math.cos(ang)), int(ey + 8 * math.sin(ang)))
        painter.setPen(color)
        painter.drawText(int(px1), int(py1) - 6, f"v={speed:.0f}px/s  {conf:.0%}")

    def _draw_stick_gauge(self, painter: QPainter) -> None:
        """vigem_network virtual right-stick gauge (bottom-right)."""
        c = self.config
        if (getattr(c, 'mouse_move_method', '') != 'vigem_network'
                or not getattr(c, 'show_stick_gauge', True)):
            return
        from core.stick_gauge import gauge_center, stick_gauge_geometry
        g = stick_gauge_geometry(
            getattr(c, 'vigem_stick_x', 0.0), getattr(c, 'vigem_stick_y', 0.0),
            getattr(c, 'vigem_net_input_deadzone', 0.0), getattr(c, 'vigem_net_game_deadzone', 0.0))
        cx, cy = gauge_center(self.width(), self.height())
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(OverlayColors.get_stick_ring_color(), 2))
        r = g["radius"]
        painter.drawEllipse(QPointF(cx, cy), r, r)
        dz_pen = QPen(OverlayColors.get_stick_deadzone_color(), 1, Qt.PenStyle.DashLine)
        if g["dz_r"] > 0:
            painter.setPen(dz_pen)
            painter.drawEllipse(QPointF(cx, cy), g["dz_r"], g["dz_r"])
        if g["game_dz_r"] > 0:
            faint = QColor(OverlayColors.get_stick_deadzone_color())
            faint.setAlpha(80)
            painter.setPen(QPen(faint, 1))
            painter.drawEllipse(QPointF(cx, cy), g["game_dz_r"], g["game_dz_r"])
        dot = QColor(OverlayColors.get_stick_dot_color())
        if not g["deflected"]:
            dot.setAlpha(90)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot)
        painter.drawEllipse(QPointF(cx + g["dot_dx"], cy + g["dot_dy"]), 5, 5)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_crosshair(self, painter: QPainter) -> None:
        """Draw a configurable crosshair dot or cross at the crosshair position (shape from
        box_style.crosshair_geometry(), the same one the preview and the Web ESP page use)."""
        if not getattr(self.config, 'show_crosshair', False):
            return
        cx = int(self.config.crosshairX)
        cy = int(self.config.crosshairY)
        g = _crosshair_geometry(self.config)
        color = QColor(*g['rgb'], 220)
        painter.setPen(QPen(color, 1))
        painter.setBrush(color)
        if g['style'] == 'cross':
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawLine(cx - g['arm'], cy, cx + g['arm'], cy)
            painter.drawLine(cx, cy - g['arm'], cx, cy + g['arm'])
        else:
            r = g['dot_radius']
            painter.drawEllipse(cx - r, cy - r, r * 2, r * 2)
        painter.setBrush(Qt.BrushStyle.NoBrush)
