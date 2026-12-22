import time as _time

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from core.preview_sections import preview_sections  # noqa: F401  (re-exported for window.py)
from ..language_manager import t
from ..theme_colors import ThemeColors


def _frame_to_pixmap(frame, max_w: int, max_h: int) -> "QPixmap | None":
    """Convert a BGRA/BGR numpy frame to a scaled QPixmap. Returns None on error."""
    import numpy as np
    if frame is None or frame.ndim < 3:
        return None
    h, w = frame.shape[:2]
    ch = frame.shape[2]
    if ch == 4:
        fmt = QImage.Format.Format_ARGB32  # ARGB32 == B,G,R,A in memory on x86
        bpl = w * 4
    elif ch == 3:
        fmt = QImage.Format.Format_BGR888
        bpl = w * 3
    else:
        return None
    # tobytes() forces a contiguous copy — PyQt6 needs bytes, not memoryview
    data = np.ascontiguousarray(frame).tobytes()
    img = QImage(data, w, h, bpl, fmt)
    pix = QPixmap.fromImage(img)
    if pix.isNull() or max_w <= 0 or max_h <= 0:
        # An empty/invalid frame or a collapsed panel: scaling a null pixmap
        # makes Qt print "QPixmap::scaled: Pixmap is a null pixmap" every tick.
        from core.logging_config import log_throttled
        import logging
        log_throttled(logging.getLogger(__name__), "preview.null_pixmap", logging.DEBUG,
                      "[Preview] skipped frame: shape=%s target=%dx%d", getattr(frame, "shape", None),
                      max_w, max_h)
        return None
    return pix.scaled(
        max_w, max_h,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _apply_crop(frame, config, region=None) -> "frame":
    """Return frame cropped to detection region if the crop toggle is on. ``region`` is the one published
    together with ``frame`` (screen_capture.get_preview()); without it the latest region is read."""
    from core.screen_capture import get_preview_region
    if not getattr(config, 'preview_crop_to_detection', False):
        return frame
    if region is None:
        region = get_preview_region()
    if not region:
        return frame
    l = max(0, int(region.get('left', 0)))
    t = max(0, int(region.get('top', 0)))
    w = max(1, int(region.get('width', frame.shape[1])))
    h = max(1, int(region.get('height', frame.shape[0])))
    cropped = frame[t:min(frame.shape[0], t + h), l:min(frame.shape[1], l + w)]
    return cropped if cropped.size else frame


def _capture_interval_ms(config) -> int:
    """Return capture interval in ms, honouring preview_fps_cap (0 = uncapped)."""
    base = max(1, int(getattr(config, 'screenshot_interval', 0.016) * 1000))
    cap = getattr(config, 'preview_fps_cap', 0)
    if cap > 0:
        return max(base, 1000 // cap)
    return base


def _roi_interval_ms(config) -> int:
    """ROI refresh interval: the stream's preview FPS cap applies, never faster than 5 Hz."""
    return max(200, _capture_interval_ms(config))


def _draw_hud_boxes(roi_rgb, boxes):
    """Draw the HUD detector's boxes (model-input coordinates) onto an RGB ROI crop."""
    if not boxes:
        return roi_rgb
    try:
        import cv2
        from core.hud_inference import get_hud_model_size
        inp_w, inp_h = get_hud_model_size()
        roi_h, roi_w = roi_rgb.shape[:2]
        scale = min(inp_w / roi_w, inp_h / roi_h)
        pad_x = (inp_w - roi_w * scale) / 2
        pad_y = (inp_h - roi_h * scale) / 2
        for (x1m, y1m, x2m, y2m, _cid, score) in boxes:
            px1 = int((x1m - pad_x) / scale)
            py1 = int((y1m - pad_y) / scale)
            px2 = int((x2m - pad_x) / scale)
            py2 = int((y2m - pad_y) / scale)
            below = score < 0
            color = (255, 140, 0) if below else (0, 255, 80)  # orange hint / green confirmed
            label = f"~{abs(score):.0%}" if below else f"{score:.0%}"
            cv2.rectangle(roi_rgb, (px1, py1), (px2, py2), color, 1)
            cv2.putText(roi_rgb, label, (max(px1, 0), max(py1 - 2, 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    except Exception as exc:
        from core.logging_config import log_throttled
        import logging
        log_throttled(logging.getLogger(__name__), "roi_preview.draw_boxes", logging.DEBUG,
                      "[ROI preview] draw error: %s", exc)
    return roi_rgb


def roi_height_hint(config) -> int:
    """Display height of the ROI image: the HUD ROI's own height for the detector, else 58."""
    if str(getattr(config, 'second_inference_mode', 'off')) != 'v2_onnx':
        return 58
    from core.hud_inference import _parse_roi, _HUD_ROI_DEFAULT_STR
    coords = getattr(config, 'hud_roi_coords', _HUD_ROI_DEFAULT_STR) or _HUD_ROI_DEFAULT_STR
    r = _parse_roi(coords) or _parse_roi(_HUD_ROI_DEFAULT_STR)
    return int(r["height"]) if r else 88


def roi_frame(config):
    """Current weapon-detection ROI as an RGB ndarray (HUD boxes drawn in), plus a change signature.

    Returns ``(None, None)`` when there is nothing to show.
    """
    mode = str(getattr(config, 'second_inference_mode', 'off')) if config is not None else 'off'
    if mode == 'v1_ocr':
        from core.ocr_inference import get_roi_image
        roi, boxes = get_roi_image(), []
    elif mode == 'v2_onnx':
        from core.hud_inference import get_hud_roi_image, get_hud_boxes
        roi, boxes = get_hud_roi_image(), get_hud_boxes()
    else:
        return None, None
    if roi is None or roi.ndim != 3 or roi.shape[2] < 3 or roi.shape[0] < 1 or roi.shape[1] < 1:
        return None, None
    sig = (id(roi), len(boxes), tuple(round(b[5], 3) for b in boxes))
    rgb = roi[:, :, :3][:, :, ::-1].copy()  # BGR(A) -> RGB
    return _draw_hud_boxes(rgb, boxes), sig


def _rgb_to_pixmap(rgb, max_w: int, max_h: int) -> "QPixmap | None":
    if rgb is None or max_w <= 0 or max_h <= 0:
        return None
    h, w = rgb.shape[:2]
    img = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
    pix = QPixmap.fromImage(img)
    if pix.isNull():
        return None
    return pix.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio,
                      Qt.TransformationMode.SmoothTransformation)


class _FpsMixin:
    """Mixin that tracks rendered-frame rate and updates a QLabel once per second."""

    def _fps_init(self, label: QLabel) -> None:
        self._fps_label   = label
        self._fps_count   = 0
        self._fps_last_ts = _time.perf_counter()

    def _fps_tick(self) -> None:
        self._fps_count += 1
        now = _time.perf_counter()
        elapsed = now - self._fps_last_ts
        if elapsed >= 1.0:
            fps = self._fps_count / elapsed
            self._fps_label.setText(f"{fps:.0f} fps")
            self._fps_count   = 0
            self._fps_last_ts = now

    def _fps_reset(self) -> None:
        self._fps_count   = 0
        self._fps_last_ts = _time.perf_counter()
        self._fps_label.setText(t("preview_fps_placeholder", "-- fps"))


class PreviewPopOutWindow(_FpsMixin, QDialog):
    """Standalone floating window showing the live capture preview."""

    def __init__(self, config, on_close=None, parent=None, roi=False):
        super().__init__(parent)
        self._config = config
        self._on_close = on_close
        self._roi = bool(roi)
        self.setWindowTitle(t("roi_popout_title", "Axiom – Capture Preview Window ROI") if roi
                            else t("preview_popout_title", "Axiom – Capture Preview Stream"))
        self.resize(640, 360)

        self._always_on_top = bool(getattr(config, 'uvc_always_on_top', True))
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, self._always_on_top)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        fps_label = QLabel(t("preview_fps_placeholder", "-- fps"))
        fps_label.setStyleSheet(f"font-size: 9px; color: {ThemeColors.TEXT_TERTIARY.get()};")
        fps_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        layout.addWidget(fps_label)

        self._label = QLabel()
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setStyleSheet("background: #111;")
        self._label.setText(t("preview_no_signal", "No signal"))
        layout.addWidget(self._label, stretch=1)

        self._fps_init(fps_label)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(_roi_interval_ms(config) if roi else _capture_interval_ms(config))

    def _refresh(self):
        wanted_on_top = bool(getattr(self._config, 'uvc_always_on_top', True))
        if wanted_on_top != self._always_on_top:
            self._always_on_top = wanted_on_top
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, wanted_on_top)
            self.show()  # re-apply native window flags — required after setWindowFlag()

        if self.isMinimized():
            # Not reading frames lets the capture side stop drawing them
            # (see screen_capture.preview_wanted()).
            return
        pw, ph = self.width() - 8, self.height() - 8
        if self._roi:
            rgb, _sig = roi_frame(self._config)
            pixmap = _rgb_to_pixmap(rgb, pw, ph)
            if pixmap:
                self._label.setPixmap(pixmap)
                self._fps_tick()
            else:
                self._label.setText(t("preview_no_signal", "No signal"))
            return
        from core.screen_capture import get_preview
        frame, region = get_preview()
        if frame is None:
            self._label.setText(t("preview_no_signal", "No signal"))
            return
        try:
            frame = _apply_crop(frame, self._config, region)
        except Exception:
            pass
        pixmap = _frame_to_pixmap(frame, pw, ph)
        if pixmap:
            self._label.setPixmap(pixmap)
            self._fps_tick()
        else:
            self._label.setText(t("preview_no_signal", "No signal"))

    def closeEvent(self, event):
        self._timer.stop()
        if callable(self._on_close):
            self._on_close()
        super().closeEvent(event)


class CapturePreviewPanel(_FpsMixin, QWidget):
    """Right-side live preview: the capture stream (NDI / UVC / UDP) on top and, below it, the
    weapon-detection ROI preview.

    Both sections have the same controls (header, FPS counter, frame, Pop out) and follow the
    Capture page's preview settings (always on top, FPS cap). window.py decides which sections
    are shown through ``setSections()`` / ``preview_sections()``; the stream's crop toggle is
    ``preview_crop_to_detection``.
    """

    def __init__(self, config=None, parent=None):
        super().__init__(parent)
        self._config = config
        self._popout: "PreviewPopOutWindow | None" = None
        self._roi_popout: "PreviewPopOutWindow | None" = None
        self._stream_on = True
        self._roi_on = False
        self._roi_sig = None
        self.setMinimumWidth(180)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 12, 8, 8)
        layout.setSpacing(8)

        # ---- stream section -------------------------------------------------
        self._stream_box = QWidget(self)
        sl = QVBoxLayout(self._stream_box)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(4)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        self._header_label = QLabel(t("preview_header", "Capture Preview Stream"))
        self._header_label.setStyleSheet(f"font-weight: bold; font-size: 11px; color: {ThemeColors.TEXT_PRIMARY.get()};")
        fps_label = QLabel(t("preview_fps_placeholder", "-- fps"))
        fps_label.setStyleSheet(f"font-size: 9px; color: {ThemeColors.TEXT_TERTIARY.get()};")
        fps_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header_row.addWidget(self._header_label)
        header_row.addStretch(1)
        header_row.addWidget(fps_label)
        sl.addLayout(header_row)

        self._frame_label = QLabel()
        self._frame_label.setMinimumSize(160, 90)
        self._frame_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._frame_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._frame_label.setStyleSheet("background: #111; border: 1px solid #333; border-radius: 4px;")
        self._frame_label.setText(t("preview_no_signal", "No signal"))
        sl.addWidget(self._frame_label, stretch=1)

        self._popout_btn = QPushButton(t("preview_popout_btn", "Pop out"))
        self._popout_btn.setFixedHeight(28)
        self._popout_btn.clicked.connect(self._onPopOut)
        sl.addWidget(self._popout_btn)
        layout.addWidget(self._stream_box, stretch=1)

        self._fps_init(fps_label)

        # ---- ROI section (below the stream, same controls) ------------------
        self._roi_box = QWidget(self)
        rl = QVBoxLayout(self._roi_box)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(4)

        roi_header = QHBoxLayout()
        roi_header.setContentsMargins(0, 0, 0, 0)
        self._roi_header_label = QLabel(t("roi_preview_header", "Capture Preview Window ROI"))
        self._roi_header_label.setStyleSheet(f"font-weight: bold; font-size: 11px; color: {ThemeColors.TEXT_PRIMARY.get()};")
        self._roi_fps_label = QLabel(t("preview_fps_placeholder", "-- fps"))
        self._roi_fps_label.setStyleSheet(f"font-size: 9px; color: {ThemeColors.TEXT_TERTIARY.get()};")
        self._roi_fps_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._roi_live = QCheckBox(t("roi_preview_live", "Live"))
        self._roi_live.setStyleSheet(f"color: {ThemeColors.TEXT_PRIMARY.get()};")
        self._roi_live.setChecked(False)
        self._roi_live.toggled.connect(self._onRoiLiveToggled)
        roi_header.addWidget(self._roi_header_label)
        roi_header.addStretch(1)
        roi_header.addWidget(self._roi_fps_label)
        rl.addLayout(roi_header)

        self._roi_label = QLabel()
        self._roi_label.setFixedHeight(58)
        self._roi_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._roi_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._roi_label.setStyleSheet("background: #111; border: 1px solid #333; border-radius: 4px;")
        self._roi_label.setText(t("preview_no_signal", "No signal"))
        rl.addWidget(self._roi_label)
        rl.addWidget(self._roi_live)   # Live sits below the ROI image, above Pop out

        self._roi_popout_btn = QPushButton(t("preview_popout_btn", "Pop out"))
        self._roi_popout_btn.setFixedHeight(28)
        self._roi_popout_btn.clicked.connect(self._onRoiPopOut)
        rl.addWidget(self._roi_popout_btn)
        layout.addWidget(self._roi_box, stretch=0)
        self._roi_box.setVisible(False)

        self._roi_fps_count = 0
        self._roi_fps_ts = _time.perf_counter()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._roi_timer = QTimer(self)
        self._roi_timer.timeout.connect(self._refreshRoi)

    def setConfig(self, config) -> None:
        self._config = config

    def setSections(self, stream: bool, roi: bool) -> None:
        """Choose which sections are shown (window.py: ``preview_sections(config)``)."""
        self._stream_on = bool(stream)
        self._roi_on = bool(roi)
        self._stream_box.setVisible(self._stream_on)
        self._roi_box.setVisible(self._roi_on)
        if self._roi_on and self._config is not None:
            try:
                self._roi_label.setFixedHeight(roi_height_hint(self._config))
            except Exception:
                self._roi_label.setFixedHeight(58)

    def retranslateUi(self) -> None:
        """Re-apply static labels after a language switch.

        The frame/FPS labels don't need this — they're refreshed continuously
        by the capture timer, which already reads the current language on
        every tick — but the headers and buttons are set once and
        never touched again otherwise.
        """
        self._header_label.setText(t("preview_header", "Capture Preview Stream"))
        self._popout_btn.setText(t("preview_popout_btn", "Pop out"))
        self._roi_header_label.setText(t("roi_preview_header", "Capture Preview Window ROI"))
        self._roi_live.setText(t("roi_preview_live", "Live"))
        self._roi_popout_btn.setText(t("preview_popout_btn", "Pop out"))

    def start(self) -> None:
        """Start the timers of the visible sections (idempotent: safe to call every second)."""
        if self._stream_on and not self._popout and not self._timer.isActive():
            self._fps_reset()
            self._timer.start(_capture_interval_ms(self._config))
        if not self._stream_on:
            self._timer.stop()
        if self._roi_on and not self._roi_popout and self._roi_live.isChecked() \
                and not self._roi_timer.isActive():
            self._roi_timer.start(_roi_interval_ms(self._config))
        if not self._roi_on:
            self._roi_timer.stop()

    def stop(self) -> None:
        self._timer.stop()
        self._roi_timer.stop()
        self._frame_label.clear()
        self._frame_label.setText(t("preview_no_signal", "No signal"))
        self._fps_reset()

    def applyFpsCap(self) -> None:
        if self._timer.isActive():
            self._timer.start(_capture_interval_ms(self._config))
        if self._roi_timer.isActive():
            self._roi_timer.start(_roi_interval_ms(self._config))
        if self._popout and self._popout.isVisible():
            self._popout._timer.start(_capture_interval_ms(self._config))
        if self._roi_popout and self._roi_popout.isVisible():
            self._roi_popout._timer.start(_roi_interval_ms(self._config))

    def _refresh(self) -> None:
        if not self.isVisible() or self.window().isMinimized():
            # Not reading frames lets the capture side stop drawing them
            # (see screen_capture.preview_wanted()).
            return
        from core.screen_capture import get_preview
        frame, region = get_preview()
        if frame is None:
            self._frame_label.setText(t("preview_no_signal", "No signal"))
            return
        try:
            if self._config is not None:
                frame = _apply_crop(frame, self._config, region)
        except Exception:
            pass
        pw = max(160, self._frame_label.width())
        ph = max(90,  self._frame_label.height())
        pixmap = _frame_to_pixmap(frame, pw, ph)
        if pixmap:
            self._frame_label.setPixmap(pixmap)
            self._fps_tick()
        else:
            self._frame_label.setText(t("preview_no_signal", "No signal"))

    def _onPopOut(self) -> None:
        if self._popout and self._popout.isVisible():
            return
        self._timer.stop()
        self._fps_reset()
        self._frame_label.setText("Preview in pop-out")
        self._popout = PreviewPopOutWindow(
            config=self._config,
            on_close=self._onPopOutClosed,
            parent=None,
        )
        self._popout.show()

    def _onPopOutClosed(self) -> None:
        self._popout = None
        self._frame_label.setText(t("preview_no_signal", "No signal"))
        self._fps_reset()
        if self._stream_on:
            self._timer.start(_capture_interval_ms(self._config))

    # ---- ROI section -------------------------------------------------------
    def _roi_fps_tick(self) -> None:
        self._roi_fps_count += 1
        now = _time.perf_counter()
        elapsed = now - self._roi_fps_ts
        if elapsed >= 1.0:
            self._roi_fps_label.setText(f"{self._roi_fps_count / elapsed:.0f} fps")
            self._roi_fps_count = 0
            self._roi_fps_ts = now

    def _roi_fps_reset(self) -> None:
        self._roi_fps_count = 0
        self._roi_fps_ts = _time.perf_counter()
        self._roi_fps_label.setText(t("preview_fps_placeholder", "-- fps"))

    def _onRoiLiveToggled(self, checked: bool) -> None:
        self._roi_sig = None
        self._roi_fps_reset()
        if checked:
            self.start()
        else:
            self._roi_timer.stop()

    def refreshRoiOnce(self) -> None:
        """Draw the ROI now (used after a manual Scan ROI, even with Live off)."""
        self._refreshRoi(force=True)

    def _refreshRoi(self, force: bool = False) -> None:
        if not self._roi_on or self._config is None:
            return
        if not force and (not self.isVisible() or self.window().isMinimized()):
            return
        try:
            self._roi_label.setFixedHeight(roi_height_hint(self._config))
            rgb, sig = roi_frame(self._config)
        except Exception:
            from core.logging_config import log_throttled
            import logging
            log_throttled(logging.getLogger(__name__), "roi_preview.refresh", logging.WARNING,
                          "[ROI preview] refresh failed", exc_info=True)
            return
        if rgb is None:
            if self._roi_sig is None:
                self._roi_label.setText(t("preview_no_signal", "No signal"))
            return
        if sig == self._roi_sig:
            return                                   # unchanged crop and boxes
        self._roi_sig = sig
        pixmap = _rgb_to_pixmap(rgb, self._roi_label.width(), self._roi_label.height())
        if pixmap:
            self._roi_label.setPixmap(pixmap)
            self._roi_fps_tick()

    def _onRoiPopOut(self) -> None:
        if self._roi_popout and self._roi_popout.isVisible():
            return
        self._roi_timer.stop()
        self._roi_fps_reset()
        self._roi_label.setText("Preview in pop-out")
        self._roi_popout = PreviewPopOutWindow(
            config=self._config, on_close=self._onRoiPopOutClosed, parent=None, roi=True)
        self._roi_popout.show()

    def _onRoiPopOutClosed(self) -> None:
        self._roi_popout = None
        self._roi_sig = None
        self._roi_label.setText(t("preview_no_signal", "No signal"))
        self._roi_fps_reset()
        self.start()
