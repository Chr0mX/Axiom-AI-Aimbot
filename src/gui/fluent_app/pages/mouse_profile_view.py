"""Mouse Profile tab of the Keys & HW page (``core/mouse_profile.py``, ``core/mouse_recorder.py``).

Record real mouse movement against a target loop, import a recording, keep stored profiles, pick the active one and
export it as ABCurves-style events. The profile does not change aiming yet: it is recorded, imported, stored, selected
and exported. Qt only (the recorder is host-side); settings persist in ``Config.mouse_profile_*``.
"""
import os
import sys
import time

from PyQt6.QtCore import QPoint, QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QFileDialog, QFrame, QHBoxLayout, QMessageBox
from qfluentwidgets import (BodyLabel, CaptionLabel, ComboBox, FluentIcon, LineEdit, MessageBoxBase, PrimaryPushButton,
                            PushButton, Slider, SpinBox, StrongBodyLabel, ToggleButton)

from core.mouse_profile import ProfileError
from core.mouse_targets import THEMES, theme_for

from ..components.notify import notify
from ..components.ui_kit import SettingCard, SettingCardGroup
from ..language_manager import t

DURATION_PRESETS = (15, 30, 60, 120)


def _fmt_summary(s: dict, theme_key: str = "", mode: str = "") -> str:
    """One line: ``30 s, 12,400 samples, 1,000 Hz, 14 targets, 12 hits (86 %), Range Grid, raw_input``."""
    if not s:
        return ""
    parts = [f"{s.get('duration_s', 0):g} s", f"{int(s.get('samples', 0)):,} {t('mp_samples', 'samples')}",
             f"{s.get('effective_hz', 0):,.0f} Hz"]
    if s.get("targets"):
        hits = int(s.get("hits", 0))
        acc = s.get("accuracy")
        parts.append(f"{int(s['targets'])} {t('mp_targets', 'targets')}, {hits} {t('mp_hits', 'hits')}"
                     + (f" ({acc * 100:.0f} %)" if acc is not None else ""))
    if theme_key:
        parts.append(theme_for(theme_key).name)
    if mode:
        parts.append(mode)
    return " | ".join(parts)


def _quality_lines(s: dict) -> list:
    out = []
    flags = s.get("flags") or []
    if "low_rate" in flags:
        out.append(t("mp_flag_low_rate", "The movement rate is low (under 100 Hz)."))
    if "irregular_timing" in flags:
        out.append(t("mp_flag_irregular", "Timing is irregular: many gaps are much longer than usual."))
    if "extreme_delta" in flags:
        out.append(t("mp_flag_extreme", "A very large single movement was recorded; check the mouse and the cable."))
    if not out:
        out.append(t("mp_flag_ok", "Rate and movement sizes look normal."))
    return out


def _makcu_v4_ready() -> bool:
    """A connected MAKCU V4 whose position estimate can stand in for a movement stream."""
    try:
        from win_utils.makcu_mouse import makcu_mouse
        return bool(makcu_mouse.is_connected() and makcu_mouse.is_mak_api)
    except Exception:
        return False


def _makcu_motion_factory(clock):
    from core.makcu_motion import ExclusiveSerialLink, MakcuMotionSource
    from win_utils.makcu_mouse import makcu_mouse
    return MakcuMotionSource(ExclusiveSerialLink(makcu_mouse), clock)


def _remote_notes(meta: dict) -> list:
    """Quality caveats for a recording made through the browser."""
    remote = meta.get("remote") or {}
    if not remote:
        return []
    out = []
    if remote.get("input") == "makcu":
        mk = remote.get("makcu") or {}
        out.append(t("mp_note_makcu", "Movement was estimated from the MAKCU position (km.getpos) polled at about {hz} Hz ({rt} ms round trip): "
                                      "times are poll times, and scaling and acceleration are not guaranteed to match the mouse's raw counts.")
                   .format(hz=int(mk.get("poll_hz") or 0), rt=mk.get("round_trip_ms_median")))
        if mk.get("recentres"):
            out.append(t("mp_note_recentre", "The pointer estimate was re-centred {n} time(s); a little movement can be missing at each one.")
                       .format(n=mk["recentres"]))
        return out
    if abs(float(remote.get("dpr", 1.0)) - 1.0) > 0.01:
        out.append(t("mp_note_dpr", "The browser ran at {p} % display scaling. Browsers may report movement in scaled pixels, so the counts "
                                     "can differ from the mouse's real counts. Use 100 % scaling and browser zoom for exact counts.")
                   .format(p=round(float(remote.get("dpr", 1.0)) * 100)))
    if not remote.get("unadjusted", True):
        out.append(t("mp_note_unadjusted", "The browser did not provide raw movement: Windows pointer acceleration may be in the data."))
    if not remote.get("raw_update", True):
        out.append(t("mp_note_coalesced", "This browser merges mouse reports per frame, so the timing is coarser than the mouse's report rate."))
    rtt = remote.get("rtt_ms_median")
    if rtt is not None:
        out.append(t("mp_note_rtt", "Link delay to Axiom: {ms} ms (the target appeared that much later than it was spawned).").format(ms=rtt))
    return out


class _ThemeCard(QFrame):
    """A selectable theme tile with a small painted preview."""

    def __init__(self, key, parent=None):
        super().__init__(parent)
        self.key = key
        self.theme = THEMES[key]
        self.selected = False
        self.on_click = None
        self.setFixedSize(QSize(196, 176))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def setSelected(self, v):
        self.selected = bool(v)
        self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self.on_click:
            self.on_click(self.key)

    def paintEvent(self, _ev):
        th = self.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        prev = self.rect().adjusted(6, 6, -6, -90)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(th.background))
        p.drawRoundedRect(prev, 8, 8)
        if th.grid:
            p.setPen(QPen(QColor(th.grid), 1))
            step = max(10, th.grid_step // 4)
            for x in range(prev.left() + step, prev.right(), step):
                p.drawLine(x, prev.top() + 2, x, prev.bottom() - 2)
            for y in range(prev.top() + step, prev.bottom(), step):
                p.drawLine(prev.left() + 2, y, prev.right() - 2, y)
        spots = [(0.3, 0.45), (0.68, 0.3), (0.55, 0.7)][:max(1, th.active)]
        for i, (fx, fy) in enumerate(spots):
            c = QPoint(int(prev.left() + prev.width() * fx), int(prev.top() + prev.height() * fy))
            r = max(6, th.radius // 4)
            p.setPen(QPen(QColor(th.target_ring), 2))
            p.setBrush(QColor(th.target_fill if i % 2 == 0 else th.target_alt))
            p.drawEllipse(c, r, r)
        border = QColor(120, 140, 255) if self.selected else QColor(128, 128, 150, 80)
        p.setPen(QPen(border, 3 if self.selected else 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 10, 10)
        p.setPen(QColor(235, 236, 245) if self.selected or _dark(self) else QColor(30, 32, 50))
        f = self.font()
        f.setBold(True)
        p.setFont(f)
        p.drawText(self.rect().adjusted(10, self.height() - 84, -8, -62), Qt.AlignmentFlag.AlignLeft, th.name)
        f.setBold(False)
        f.setPointSize(max(7, f.pointSize() - 1))
        p.setFont(f)
        p.setPen(QColor(150, 154, 180))
        p.drawText(self.rect().adjusted(10, self.height() - 64, -8, -4), Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap,
                   th.description)


def _dark(widget) -> bool:
    try:
        from qfluentwidgets import isDarkTheme
        return bool(isDarkTheme())
    except Exception:
        return True


class RecordSettingsDialog(MessageBoxBase):
    """Duration, theme and cursor speed, plus what the capture will use. ``values()`` after ``exec()``."""

    def __init__(self, parent, theme, duration_s, scale, raw_available, target="auto", auto_target="local",
                 mouse_input="auto", auto_input="browser"):
        super().__init__(parent)
        self._theme = theme if theme in THEMES else "range_grid"
        self.viewLayout.addWidget(StrongBodyLabel(t("mp_record_title", "Record a mouse profile")))
        self._autoTarget = auto_target
        self.noteLabel = CaptionLabel("")
        self.noteLabel.setWordWrap(True)
        self.viewLayout.addWidget(self.noteLabel)
        drow = QHBoxLayout()
        drow.addWidget(BodyLabel(t("mp_record_on", "Record on")))
        self.destCombo = ComboBox()
        auto_name = t("mp_dest_web", "Web overlay page") if auto_target == "web" else t("mp_dest_local", "This PC (full screen)")
        self.destCombo.addItem(f"{t('mp_dest_auto', 'Auto')}: {auto_name}", userData="auto")
        self.destCombo.addItem(t("mp_dest_local", "This PC (full screen)"), userData="local")
        self.destCombo.addItem(t("mp_dest_web", "Web overlay page"), userData="web")
        self.destCombo.setCurrentIndex({"auto": 0, "local": 1, "web": 2}.get(target, 0))
        self.destCombo.setMinimumWidth(260)
        drow.addWidget(self.destCombo)
        drow.addStretch(1)
        self.viewLayout.addLayout(drow)
        irow = QHBoxLayout()
        self.inputLabel = BodyLabel(t("mp_input_from", "Mouse movement from"))
        irow.addWidget(self.inputLabel)
        self.inputCombo = ComboBox()
        name_browser = t("mp_input_browser", "The overlay page (browser, raw)")
        name_makcu = t("mp_input_makcu", "MAKCU (estimated, V4)")
        self.inputCombo.addItem(f"{t('mp_dest_auto', 'Auto')}: {name_makcu if auto_input == 'makcu' else name_browser}", userData="auto")
        self.inputCombo.addItem(name_browser, userData="browser")
        self.inputCombo.addItem(name_makcu, userData="makcu")
        self.inputCombo.setCurrentIndex({"auto": 0, "browser": 1, "makcu": 2}.get(mouse_input, 0))
        self.inputCombo.setMinimumWidth(260)
        irow.addWidget(self.inputCombo)
        irow.addStretch(1)
        self.inputRow = irow
        self.viewLayout.addLayout(irow)
        self._autoInput = auto_input
        row = QHBoxLayout()
        row.addWidget(BodyLabel(t("mp_duration", "Duration")))
        self._chips = []
        for secs in DURATION_PRESETS:
            b = ToggleButton(f"{secs}s")
            b.clicked.connect(lambda _c=False, s=secs: self._setDuration(s))
            self._chips.append((secs, b))
            row.addWidget(b)
        self.custom = SpinBox()
        self.custom.setRange(5, 600)
        self.custom.setSuffix(" s")
        self.custom.setValue(int(duration_s))
        self.custom.valueChanged.connect(self._syncChips)
        row.addWidget(self.custom)
        row.addStretch(1)
        self.viewLayout.addLayout(row)
        self._syncChips(self.custom.value())

        self.viewLayout.addWidget(BodyLabel(t("mp_theme", "Theme / map")))
        tiles = QHBoxLayout()
        self._cards = {}
        for key in THEMES:
            card = _ThemeCard(key)
            card.on_click = self._pickTheme
            self._cards[key] = card
            tiles.addWidget(card)
        tiles.addStretch(1)
        self.viewLayout.addLayout(tiles)
        self._pickTheme(self._theme)

        srow = QHBoxLayout()
        srow.addWidget(BodyLabel(t("mp_cursor_speed", "Cursor speed")))
        self.speed = Slider(Qt.Orientation.Horizontal)
        self.speed.setRange(20, 400)
        self.speed.setValue(int(round(float(scale) * 100)))
        self.speed.setMinimumWidth(220)
        self.speedLabel = BodyLabel("")
        self.speed.valueChanged.connect(self._syncSpeed)
        srow.addWidget(self.speed)
        srow.addWidget(self.speedLabel)
        srow.addStretch(1)
        self.viewLayout.addLayout(srow)
        self._syncSpeed(self.speed.value())

        self._rawAvailable = bool(raw_available)
        self.captureLabel = CaptionLabel("")
        self.captureLabel.setWordWrap(True)
        self.viewLayout.addWidget(self.captureLabel)
        self.destCombo.currentIndexChanged.connect(lambda _i: self._syncDest())
        self.inputCombo.currentIndexChanged.connect(lambda _i: self._syncDest())
        self._syncDest()
        self.yesButton.setText(t("mp_start", "Start"))
        self.cancelButton.setText(t("mp_cancel", "Cancel"))
        self.widget.setMinimumWidth(660)

    def _syncDest(self):
        """The two captions describe whichever recorder the choice will start."""
        pick = self.target()
        web = (self._autoTarget if pick == "auto" else pick) == "web"
        self.inputLabel.setVisible(web)
        self.inputCombo.setVisible(web)
        ipick = self.mouseInput()
        makcu = web and (self._autoInput if ipick == "auto" else ipick) == "makcu"
        if web and makcu:
            self.noteLabel.setText(t("mp_record_note_makcu", "The Web overlay page shows the targets full screen on the PC your mouse is plugged "
                                                             "into. The mouse movement is read from the MAKCU by Axiom, not by the page. Only mouse "
                                                             "movement and buttons are used, only while it runs."))
            self.captureLabel.setText(t("mp_capture_makcu", "MAKCU V4 has no movement stream: the position estimate (km.getpos) is polled about 1,500 "
                                                            "times a second and differenced. Times are poll times and the rate and scaling are "
                                                            "estimates; the profile is marked as such."))
        elif web:
            self.noteLabel.setText(t("mp_record_note_web", "The Web overlay page shows the targets full screen on the PC your mouse is plugged "
                                                           "into and captures the mouse there. Only mouse movement and buttons are sent, only "
                                                           "while it runs."))
            self.captureLabel.setText(t("mp_capture_web", "Browser Pointer Lock: raw movement where the browser supports it (Chromium). Times "
                                                          "come from the browser; the measured rate is stored and shown after the run."))
        else:
            self.noteLabel.setText(t("mp_record_note", "A full-screen window locks the mouse and shows targets. Click them as you normally "
                                                       "would. Only mouse movement and buttons are recorded, only while the window is open."))
            self.captureLabel.setText(
                t("mp_capture_raw", "Raw input: available. Reports are timed when received; the measured rate is stored and shown after the run.")
                if self._rawAvailable else
                t("mp_capture_fallback", "Raw input is not available here: a lower-quality fallback is used and marked in the profile."))

    def _setDuration(self, secs):
        self.custom.setValue(int(secs))

    def _syncChips(self, value):
        for secs, b in self._chips:
            b.setChecked(int(value) == secs)

    def _pickTheme(self, key):
        self._theme = key
        for k, c in self._cards.items():
            c.setSelected(k == key)

    def _syncSpeed(self, v):
        self.speedLabel.setText(f"{v / 100:.2f} px / count")

    def values(self):
        return self._theme, int(self.custom.value()), self.speed.value() / 100.0

    def target(self):
        return self.destCombo.currentData() or "auto"

    def mouseInput(self):
        return self.inputCombo.currentData() or "auto"


class SummaryDialog(MessageBoxBase):
    """Post-run (or post-import) summary. ``choice`` is ``"save"``, ``"rerecord"`` or ``"discard"`` after ``exec()``."""

    def __init__(self, parent, title, summary, theme_key, mode, notes=None, default_name="", allow_rerecord=True,
                 save_text=None):
        super().__init__(parent)
        self.choice = "discard"
        self.viewLayout.addWidget(StrongBodyLabel(title))
        line = BodyLabel(_fmt_summary(summary, theme_key, mode))
        line.setWordWrap(True)
        self.viewLayout.addWidget(line)
        rows = [f"{t('mp_median_dt', 'Median time between reports')}: {summary.get('median_dt_us', 0):,.0f} us",
                f"{t('mp_measured_hz', 'Measured rate')}: {summary.get('effective_hz', 0):,.0f} Hz",
                f"{t('mp_max_delta', 'Largest single movement')}: {summary.get('max_delta_counts', 0):,} counts"]
        if summary.get("clicks"):
            rows.append(f"{t('mp_clicks', 'Clicks')}: {summary['clicks']}  ({summary.get('hits', 0)} {t('mp_hits', 'hits')})")
        for r in rows + _quality_lines(summary) + list(notes or []):
            c = CaptionLabel(r)
            c.setWordWrap(True)
            self.viewLayout.addWidget(c)
        nrow = QHBoxLayout()
        nrow.addWidget(BodyLabel(t("mp_name", "Name")))
        self.nameEdit = LineEdit()
        self.nameEdit.setMaxLength(40)
        self.nameEdit.setText(default_name)
        self.nameEdit.setMinimumWidth(240)
        nrow.addWidget(self.nameEdit)
        nrow.addStretch(1)
        self.viewLayout.addLayout(nrow)
        self.yesButton.setText(save_text or t("mp_save", "Save Profile"))
        self.cancelButton.setText(t("mp_discard", "Discard"))
        if allow_rerecord:
            self.rerecordBtn = PushButton(t("mp_rerecord", "Re-record"))
            self.rerecordBtn.clicked.connect(self._onRerecord)
            self.buttonLayout.insertWidget(1, self.rerecordBtn, 1, Qt.AlignmentFlag.AlignVCenter)
        self.yesButton.clicked.connect(lambda: setattr(self, "choice", "save"))
        self.widget.setMinimumWidth(620)

    def _onRerecord(self):
        self.choice = "rerecord"
        self.accept()


class RemoteRecordDialog(MessageBoxBase):
    """Axiom's side of a web-hosted recording: where to open the page, and what it is doing. Closes by itself when the
    session ends. ``rec`` is a ``core.remote_recorder.RemoteRecorder``; cancelling it ends the run (partial data kept)."""

    def __init__(self, parent, rec, url):
        super().__init__(parent)
        self._rec = rec
        self.viewLayout.addWidget(StrongBodyLabel(t("mp_web_title", "Recording on the Web overlay page")))
        if getattr(rec, "input_source", "browser") == "makcu":
            note = CaptionLabel(t(
                "mp_web_body_makcu", "Open the Web ESP overlay on any screen you will look at (an already open page switches to the recorder "
                                     "and starts by itself). Axiom reads the mouse movement and buttons from the MAKCU, so the page needs no click."))
        else:
            note = CaptionLabel(t(
                "mp_web_body", "Open the Web ESP overlay on the PC your mouse is plugged into (an already open page switches to the "
                               "recorder by itself), then click in the page. Only mouse movement and buttons are sent, only for this run."))
        note.setWordWrap(True)
        self.viewLayout.addWidget(note)
        self.urlLabel = BodyLabel(url or t("mp_web_no_url", "(the overlay address is unknown: is Web ESP enabled?)"))
        self.urlLabel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.viewLayout.addWidget(self.urlLabel)
        self.copyBtn = PushButton(FluentIcon.COPY, t("mp_web_copy", "Copy address"))
        self.copyBtn.setEnabled(bool(url))
        self.copyBtn.clicked.connect(lambda: QApplication.clipboard().setText(url))
        crow = QHBoxLayout()
        crow.addWidget(self.copyBtn)
        crow.addStretch(1)
        self.viewLayout.addLayout(crow)
        self.statusLabel = BodyLabel("")
        self.statusLabel.setWordWrap(True)
        self.viewLayout.addWidget(self.statusLabel)
        self.yesButton.hide()
        self.cancelButton.setText(t("mp_cancel", "Cancel"))
        self.cancelButton.clicked.connect(self._onCancel)
        self.widget.setMinimumWidth(620)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._tick()

    def statusText(self, st):
        state = st["state"]
        if state == "waiting":
            if getattr(self._rec, "input_source", "browser") == "makcu":
                text = t("mp_web_waiting_makcu", "Waiting for the overlay page. Open it: it starts by itself, no click needed.")
            else:
                text = t("mp_web_waiting", "Waiting for the overlay page. Open it and click anywhere to start.")
            if st.get("error"):
                text += "\n" + t("mp_web_error", "Last start failed: {e}").format(e=st["error"])
            return text
        if state == "active":
            if st["phase"] == "countdown":
                return t("mp_web_countdown", "Page connected ({ip}). Starting in {s} s...").format(ip=st["client_ip"], s=max(1, round(st["remaining_s"])))
            secs = max(0, int(round(st["remaining_s"])))
            hz = f"{st['hz']:,} Hz" if st["hz"] else "-- Hz"
            line = t("mp_web_recording", "Recording {m}:{s:02d}   hits {h}/{c}   {hz}").format(
                m=secs // 60, s=secs % 60, h=st["hits"], c=st["clicks"], hz=hz)
            if not st["hz"] and self._rec.duration_s - st["remaining_s"] > 3.0:
                line += "\n" + t("mp_web_no_move", "No mouse movement has arrived from the page yet. The mouse must be plugged into "
                                                    "the PC that shows the page (through MAKCU).")
            return line
        return ""

    def _tick(self):
        self._rec.poll()
        st = self._rec.status()
        if st["state"] in ("finished", "cancelled"):
            self._timer.stop()
            self.accept()
            return
        self.statusLabel.setText(self.statusText(st))
        self.cancelButton.setText(t("mp_stop", "Stop") if st["state"] == "active" else t("mp_cancel", "Cancel"))

    def _onCancel(self):
        self._rec.cancel()

    def done(self, code):
        self._timer.stop()
        self._rec.cancel()                    # closing the dialog any other way also ends the run
        super().done(code)


class MouseProfileView:
    """Owns the group; the page adds ``group`` to its layout and calls ``load()``/``retranslate()``."""

    def __init__(self, parent, page):
        self._page = page
        self._config = None
        self._loading = False
        self._recorder = None
        self._profiles = []
        self._listed_at = 0.0
        self._lastSettings = None
        self.group = SettingCardGroup(t("mp_group", "Mouse Profile"), parent)

        self.profileCombo = ComboBox()
        self.profileCombo.setMinimumWidth(220)
        self.deleteBtn = PushButton(FluentIcon.DELETE, t("mp_delete", "Delete"))
        self.activeCard = SettingCard(FluentIcon.PEOPLE, "", "", self.group)
        self.activeCard.hBoxLayout.addWidget(self.profileCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.activeCard.hBoxLayout.addWidget(self.deleteBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.activeCard.hBoxLayout.addSpacing(16)

        self.summaryCard = SettingCard(FluentIcon.INFO, "", "", self.group)

        self.recordBtn = PrimaryPushButton(FluentIcon.CAMERA, t("mp_record", "Record"))
        self.importBtn = PushButton(FluentIcon.FOLDER, t("mp_import", "Import"))
        self.recordBtn.setMinimumWidth(130)
        self.importBtn.setMinimumWidth(130)
        self.actionsCard = SettingCard(FluentIcon.PLAY, "", "", self.group)
        self.actionsCard.hBoxLayout.addWidget(self.recordBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.actionsCard.hBoxLayout.addSpacing(8)
        self.actionsCard.hBoxLayout.addWidget(self.importBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.actionsCard.hBoxLayout.addSpacing(16)

        self.exportBtn = PushButton(FluentIcon.SHARE, t("mp_export", "Export"))
        self.exportCard = SettingCard(FluentIcon.SHARE, "", "", self.group)
        self.exportCard.hBoxLayout.addWidget(self.exportBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.exportCard.hBoxLayout.addSpacing(16)

        for card in (self.activeCard, self.summaryCard, self.actionsCard, self.exportCard):
            self.group.addSettingCard(card)

        self.recordBtn.clicked.connect(self._onRecord)
        self.importBtn.clicked.connect(self._onImport)
        self.deleteBtn.clicked.connect(self._onDelete)
        self.exportBtn.clicked.connect(self._onExport)
        self.profileCombo.currentIndexChanged.connect(self._onProfilePicked)
        self.retranslate()

    # ── text ───────────────────────────────────────────────────────────────────────────────────
    def retranslate(self):
        self.group.titleLabel.setText(t("mp_group", "Mouse Profile"))
        self.activeCard.titleLabel.setText(t("mp_active", "Active profile"))
        self.activeCard.setContent(t("mp_active_desc", "The stored profile that is selected. It does not change aiming yet."))
        self.summaryCard.titleLabel.setText(t("mp_summary", "Summary"))
        self.actionsCard.titleLabel.setText(t("mp_actions", "Record or import"))
        self.actionsCard.setContent(t("mp_actions_desc", "Record real mouse movement against a target loop, or import a recording (JSON, NPZ or CSV)."))
        self.exportCard.titleLabel.setText(t("mp_export_title", "Export for ABCurves"))
        self.exportCard.setContent(t("mp_export_desc", "Write the active profile as ABCurves-style event files. Follows ABCurves' published example layout; not verified as training data."))
        self.recordBtn.setText(t("mp_record", "Record"))
        self.importBtn.setText(t("mp_import", "Import"))
        self.deleteBtn.setText(t("mp_delete", "Delete"))
        self.exportBtn.setText(t("mp_export", "Export"))
        self._updateSummary()

    # ── state ──────────────────────────────────────────────────────────────────────────────────
    def load(self, config, force=False):
        self._config = config
        now = time.monotonic()
        if force or now - self._listed_at > 5.0:
            self._refreshProfiles()
        self.recordBtn.setEnabled(self._recorderAvailable())
        self.recordBtn.setToolTip("" if self._recorderAvailable() else t("mp_record_needs_windows", "Recording needs Windows."))
        self._updateSummary()

    def _recorderAvailable(self):
        return sys.platform == "win32" or bool(os.environ.get("AXIOM_MOUSE_RECORDER_ANY"))

    def _refreshProfiles(self):
        from core import mouse_profile as mp
        self._listed_at = time.monotonic()
        try:
            rows = mp.list_profiles()
        except OSError:
            rows = []
        names = [r["name"] for r in rows]
        if names == [r["name"] for r in self._profiles]:
            self._profiles = rows
            return
        self._profiles = rows
        self._loading = True
        try:
            self.profileCombo.clear()
            self.profileCombo.addItem(t("mp_none", "(none)"), userData="")
            for r in rows:
                self.profileCombo.addItem(r["name"], userData=r["name"])
            active = getattr(self._config, "mouse_profile_active", "") if self._config else ""
            idx = names.index(active) + 1 if active in names else 0
            self.profileCombo.setCurrentIndex(idx)
        finally:
            self._loading = False

    def _activeRow(self):
        active = getattr(self._config, "mouse_profile_active", "") if self._config else ""
        for r in self._profiles:
            if r["name"] == active:
                return r
        return None

    def _updateSummary(self):
        row = self._activeRow()
        has = row is not None
        if has:
            text = _fmt_summary(row.get("summary") or {}, row.get("theme", ""))
        else:
            text = t("mp_no_profile", "No active profile. Record or import one.")
        self.summaryCard.setContent(text)
        self.deleteBtn.setEnabled(has)
        self.exportBtn.setEnabled(has)
        if has and self.profileCombo.currentIndex() != self._profiles.index(row) + 1 and not self._loading:
            self._loading = True
            self.profileCombo.setCurrentIndex(self._profiles.index(row) + 1)
            self._loading = False

    def _setActive(self, name):
        if self._config is not None:
            self._config.mouse_profile_active = name or ""
        self._refreshProfiles()
        self._updateSummary()

    def _onProfilePicked(self, _idx):
        if self._loading:
            return
        name = self.profileCombo.currentData() or ""
        self._setActive(name)

    # ── actions ────────────────────────────────────────────────────────────────────────────────
    def _window(self):
        return self._page.window()

    def _onRecord(self):
        cfg = self._config
        theme = getattr(cfg, "mouse_profile_theme", "range_grid")
        duration = int(getattr(cfg, "mouse_profile_duration_s", 30))
        scale = float(getattr(cfg, "mouse_profile_cursor_scale", 1.0))
        from core import remote_recorder
        from core.mouse_recorder import RawInputSource
        dlg = RecordSettingsDialog(self._window(), theme, duration, scale, RawInputSource.available(),
                                   getattr(cfg, "mouse_profile_target", "auto"),
                                   remote_recorder.default_destination(cfg) if cfg is not None else "local",
                                   getattr(cfg, "mouse_profile_input", "auto"),
                                   remote_recorder.resolve_input(cfg, _makcu_v4_ready()) if cfg is not None else "browser")
        if not dlg.exec():
            return
        theme, duration, scale = dlg.values()
        if cfg is not None:
            cfg.mouse_profile_theme, cfg.mouse_profile_duration_s, cfg.mouse_profile_cursor_scale = theme, duration, scale
            cfg.mouse_profile_target = dlg.target()
            cfg.mouse_profile_input = dlg.mouseInput()
        self._launch(theme, duration, scale)

    def _launch(self, theme, duration, scale):
        from core import remote_recorder
        self._lastSettings = (theme, duration, scale)
        if self._config is not None and remote_recorder.resolve_destination(self._config) == "web":
            self._launchWeb(theme, duration, scale)
            return
        from ..components.mouse_recorder_window import MouseRecorderWindow
        win = self._window()
        screen = QGuiApplication.screenAt(win.mapToGlobal(QPoint(win.width() // 2, win.height() // 2))) or QGuiApplication.primaryScreen()
        self._recorder = MouseRecorderWindow(theme=theme, duration_s=duration, px_per_count=scale, screen=screen)
        self._recorder.finished.connect(self._onRecorded)
        self._recorder.begin()

    def _launchWeb(self, theme, duration, scale):
        """Record on the Web ESP overlay page (two-PC setups): the page draws and captures, Axiom runs the session."""
        from core import esp_server, remote_recorder
        cfg, win = self._config, self._window()
        if not esp_server.is_running():
            ans = QMessageBox.question(win, t("mp_web_off_title", "Web overlay is off"), t(
                "mp_web_off", "The target map is shown on the Web ESP overlay page, but the Web ESP server is off. Turn it on now?"))
            if ans != QMessageBox.StandardButton.Yes:
                return
            from core import app_controller
            if not app_controller.set_web_esp_enabled(cfg, True):
                notify(win, "error", t("mp_web_failed", "Could not start the Web overlay server"),
                       t("mp_web_failed_desc", "Check the Web ESP ports on the Visuals page."))
                return
        ready = _makcu_v4_ready()
        source = remote_recorder.resolve_input(cfg, ready)
        if source == "makcu" and not ready:
            notify(win, "error", t("mp_makcu_needed", "Connect the MAKCU first"),
                   t("mp_makcu_needed_desc", "MAKCU input needs a connected MAKCU V4 (Keys & HW). Connect it, or pick the overlay page as the input."))
            return
        rec = remote_recorder.RemoteRecorder(theme=theme, duration_s=duration, px_per_count=scale, input_source=source,
                                             motion_factory=_makcu_motion_factory if source == "makcu" else None)
        if not remote_recorder.register(rec):
            notify(win, "warning", t("mp_web_busy", "A web recording is already open"), "")
            return
        try:
            RemoteRecordDialog(win, rec, esp_server.connect_url()).exec()
        finally:
            rec.cancel()
            remote_recorder.unregister(rec)
        session = rec.result_session()
        if session is not None:
            self._onRecorded(session)

    def _onRecorded(self, session):
        self._recorder = None
        win = self._window()
        win.raise_()
        win.activateWindow()
        reason = {"timer": "", "esc": t("mp_stopped_esc", "Stopped early with ESC."),
                  "focus_lost": t("mp_stopped_focus", "Stopped: the recorder window lost focus."),
                  "overflow": t("mp_stopped_overflow", "Stopped: the event buffer was full."),
                  "abort": t("mp_stopped_abort", "The recorder window was closed."),
                  "disconnected": t("mp_stopped_disconnected", "Stopped: the overlay page stopped sending data."),
                  "input_lost": t("mp_stopped_input", "Stopped: the MAKCU stopped answering.")}.get(session.reason, "")
        try:
            rec = session.result()
        except ProfileError as exc:
            notify(win, "warning", t("mp_nothing", "Nothing to save"), str(exc))
            return
        from core import mouse_profile as mp
        summary = mp.summarize(rec)
        notes = ([reason] if reason else []) + _remote_notes(rec.meta)
        dlg = SummaryDialog(win, t("mp_run_done", "Recording finished"), summary, rec.meta.get("theme", ""),
                            rec.meta.get("capture_mode", ""), notes,
                            default_name=f"{rec.meta.get('theme', 'profile')}_{time.strftime('%Y%m%d_%H%M%S')}")
        dlg.exec()
        if dlg.choice == "rerecord" and self._lastSettings:
            self._launch(*self._lastSettings)
        elif dlg.choice == "save":
            self._saveRecording(rec, dlg.nameEdit.text())

    def _saveRecording(self, rec, name):
        from core import mouse_profile as mp
        try:
            saved = mp.save_package(rec, name)
        except (OSError, ProfileError) as exc:
            notify(self._window(), "error", t("mp_save_failed", "Could not save the profile"), str(exc))
            return
        self._setActive(saved)
        notify(self._window(), "success", t("mp_saved", "Profile saved"), saved)

    def _onImport(self):
        from core import mouse_profile as mp
        win = self._window()
        path, _ = QFileDialog.getOpenFileName(win, t("mp_import_title", "Import a recording"), "",
                                              "Mouse recordings (*.json *.npz *.csv);;All files (*)")
        if not path:
            return
        try:
            res = mp.import_file(path)
        except ProfileError as exc:
            notify(win, "error", t("mp_import_failed", "Could not import"), str(exc))
            return
        summary = mp.summarize(res.recording)
        dlg = SummaryDialog(win, t("mp_import_summary", "Imported recording"), summary, res.recording.meta.get("theme", ""),
                            res.recording.meta.get("capture_mode", ""), res.notes, default_name=res.source,
                            allow_rerecord=False, save_text=t("mp_load_active", "Load as Active Profile"))
        dlg.exec()
        if dlg.choice == "save":
            self._saveRecording(res.recording, dlg.nameEdit.text() or res.source)

    def _onDelete(self):
        row = self._activeRow()
        if not row:
            return
        ans = QMessageBox.question(self._window(), t("mp_delete", "Delete"),
                                   t("mp_delete_confirm", "Delete this profile and its data file?") + f"\n\n{row['name']}")
        if ans != QMessageBox.StandardButton.Yes:
            return
        from core import mouse_profile as mp
        mp.delete_profile(row["name"])
        self._setActive("")

    def _onExport(self):
        row = self._activeRow()
        if not row:
            return
        from core import mouse_profile as mp
        from core.abcurves_export import default_export_dir, export_abcurves
        win = self._window()
        try:
            rec = mp.load_package(row["name"])
            out = default_export_dir(row["name"])
            index = export_abcurves(rec, out)
        except (ProfileError, OSError) as exc:
            notify(win, "error", t("mp_export_failed", "Could not export"), str(exc))
            return
        skipped = len(index.get("skipped", []))
        notify(win, "success", t("mp_exported", "Exported"),
               f"{len(index['events'])} {t('mp_events', 'events')}"
               + (f", {skipped} {t('mp_skipped', 'skipped')}" if skipped else "") + f"\n{out}")
