# aim_page.py
"""Aim Assist Page - Move Method, Arduino, Xbox, PID, Target Priority, Target Tracking"""

import os
import re
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QStackedWidget, QMessageBox,
    QLineEdit, QSpinBox, QDoubleSpinBox, QFrame,
)
from PyQt6.QtGui import QDesktopServices, QPainter, QColor, QPen
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from qfluentwidgets import (
    FluentIcon,
    ComboBox, SegmentedWidget,
    BodyLabel, CaptionLabel, PushButton, CheckBox,
)
from ..components.ui_kit import SettingCard, SwitchSettingCard, SettingCardGroup
from core.aim_coupling import click_method_for_move
from core.paths import src_dir
from ..components.combo_utils import reset_items
from ..components.notify import notify
from core.config import AIM_START_DELAY_MAX_MS

from ..components.slider_spin_card import SliderLabelCard, SliderSpinCard

from ..base_page import BasePage
from ..language_manager import t
from ..theme_colors import ThemeColors

# Measurement noise is the opposite of process noise: a higher value makes the filter trust the
# detections less, so the point is smoother but slower (it used to share process noise's text).
_KALMAN_MEAS_NOISE_DESC = "Higher = smoother but slower to react; lower = trusts each detection more"

# Advanced Aim Tuning cards: (attribute, title key, English title, description key | None, English description).
# One table drives retranslateUi(), so a language switch refreshes every one of them (they used to keep
# the text of the language the page was built in).
_TUNING_TEXT = (
    ("predictionAdaptiveLeadCard", "prediction_adaptive_lead", "Adaptive Lead",
     "prediction_adaptive_lead_desc", "Stretch the time lead when the mouse is moving slowly"),
    ("captureTimestampsCard", "prediction_capture_timestamps", "Capture Timestamps",
     "prediction_capture_timestamps_desc", "Time each sample by when its frame was captured, not when it was processed"),
    ("lsqFitCard", "prediction_lsq_fit", "Least-Squares Velocity",
     "prediction_lsq_fit_desc", "Fit the speed through every point in the history, not just the oldest and newest"),
    ("velocityDeadzoneCard", "prediction_velocity_deadzone", "Velocity Deadzone",
     "prediction_velocity_deadzone_desc", "Target speeds at or below this give no lead; faster ones are reduced by it. Filters out detection jitter on a standing target"),
    ("emaSmoothingCard", "aim_ema_smoothing_enabled", "Aim Step Smoothing", "aim_ema_smoothing_desc",
     "Smooths each mouse step after the PID. Separate from Estimator Smoothing (Anchor Estimator)"),
    ("emaAmountCard", "aim_ema_smoothing", "Step Smoothing Response",
     "aim_ema_smoothing_amount_desc", "How much of each new step is used. 100% = no smoothing; lower = smoother but slower to react"),
    ("aimXOffsetCard", "aim_x_offset_frac", "Aim X Offset",
     "aim_x_offset_frac_desc", "Shift the aim point sideways, as a % of the box width"),
    ("aimYOffsetCard", "aim_y_offset_frac", "Aim Y Offset",
     "aim_y_offset_frac_desc", "Shift the aim point up or down, as a % of the box height (positive = down)"),
)

# Recoil pattern cards (core/recoil_pattern.py): attr -> (i18n key, English title, English description).
_RECOIL_TEXT = {
    "recoilEnableCard": ("recoil_enabled", "Recoil Pattern",
                         "While you fire, add the active weapon's recorded pull-down pattern to the aim movement. The weapon comes from the weapon detector (Weapon Detection on the Inference page); the patterns are yours: edit user/weapon_profiles.json (see docs/RECOIL_PATTERN.md). A weapon without a pattern gets no compensation. Follows the Aim Start Delay (the pattern counts from your first shot) and by default is only applied while the aim is on a target (see Recoil While On Target / Recoil Without Target)."),
    "recoilStrengthCard": ("recoil_strength", "Recoil Strength",
                           "How much of the recorded pattern is applied (100% = as recorded)."),
    "recoilScaleCard": ("recoil_scale", "Recoil Scale",
                        "Mouse counts per pattern unit. Hand-written patterns in mouse counts keep 1.0; imported trajectory data is in normalized units and needs a larger value (see docs/RECOIL_PATTERN.md)."),
    "recoilOnTargetCard": ("recoil_on_target", "Recoil While On Target",
                           "Add the pattern while a target is being aimed at. Turn off to use recoil control only when no target is in view (needs Recoil Without Target; with both off no recoil is applied)."),
    "recoilNoTargetCard": ("recoil_without_target", "Recoil Without Target",
                           "Keep compensating the pattern while you fire with the aim engaged but no target in view (aiming at an empty angle, or a target just lost). Needs the aim to be engaged (aim key, toggle or Always Aim): detection does not run otherwise."),
    "recoilContextCard": ("recoil_context", "Detected Weapon",
                          "Weapon currently read by the detector and whether its profile has a recoil pattern."),
}

# Lock timing / switching cards, all behind Sticky Target Lock (they used to be on the Inference page):
# (attribute, title key, English title, English description, icon, min, max, suffix, config field, scale, default).
# The value is stored as `field = widget / scale`. One table drives construction, load, wiring, visibility
# and retranslateUi().
# Target proximity layer (core/target_relations.py) cards in the Target Priority group:
# attr, i18n key, title, description.
_PROXIMITY_TEXT = {
    "proximityEnableCard": ("proximity_enabled", "Target Proximity Analysis",
                            "Rates how steady each detection is and keeps two neighbouring targets from swapping back and forth: a lucky confidence spike no longer decides, and the Anchor FOV holds its pick. Feeds the Composite score; draw the near/far link under Visuals."),
    "proximityStrengthCard": ("proximity_strength", "Proximity Strength",
                              "How strongly the analysis changes the Composite score and the Anchor FOV's choice. 0 = no effect."),
    "proximityCompeteCard": ("proximity_compete", "Competing Distance",
                             "Two detections compete when their centres are within this share of a box width."),
    "proximityDwellCard": ("proximity_dwell", "Swap Delay",
                           "How long a rival must stay clearly closer before the near/far order (and the Anchor FOV pick) swaps."),
}

_LOCK_CARDS = (
    ("lostTimeoutCard", "lost_target_timeout", "Lost Target Timeout",
     "Longest time without a valid detection before the lock is released and the target forgotten. Aim is held only for Lock Persistence (which is capped by this); the target stays reacquirable until this elapses.",
     "HISTORY", 0, 10000, "ms", "lost_target_timeout_ms", 1, 1500),
    ("minLockCard", "min_lock_duration", "Minimum Target Lock Duration",
     "A lock can't be swapped for another target sooner than this after it was acquired. Never delays releasing a target that is really gone.",
     "PIN", 0, 2000, "ms", "min_lock_duration_ms", 1, 150),
    ("switchThresholdCard", "target_switch_threshold", "Target Switch Threshold",
     "How much better (as a % of the priority score) another target must be before it replaces the current one. 100% = never switch while the current target is visible.",
     "SYNC", 0, 100, "%", "target_switch_threshold", 100, 0.35),
    ("reacquireRadiusCard", "reacquire_radius", "Reacquisition Radius",
     "A target reappearing within this distance of where the lost one was last seen (extrapolated by its velocity) is treated as the same target.",
     "ZOOM_IN", 0, 1000, "px", "reacquire_radius_px", 1, 150),
    ("trackConfCard", "tracking_confidence", "Tracking Confidence",
     "Minimum confidence to KEEP an existing lock. A new target still needs Min Confidence (Inference page, Detection Settings), so a lock survives brief confidence dips. 0 = same as Min Confidence.",
     "CERTIFICATE", 0, 100, "%", "tracking_confidence", 100, 0.0),
)

# "disabled" (the master switch covers it) and "linear" (= Velocity with Acceleration 0) are retired;
# config.migrate_anchor_settings() turns old values into these on load.
_ANCHOR_MODES = ("velocity_accel", "smoothed", "adaptive")

# Anchor Estimator cards (the Inference page's Box Prediction / FOV layer uses this estimator):
# (attribute, title key, English title, English description) - one table for construction and retranslateUi().
_ANCHOR_EST_TEXT = (
    ("anchorModeCard", "anchor_mode", "Estimator Mode",
     "Velocity: the current velocity, plus acceleration by the Acceleration setting (0% = velocity only). Smoothed: smooths velocity and acceleration to cut jitter. Adaptive: smoothed, and the lead follows confidence, stability and direction changes."),
    ("anchorStrengthCard", "anchor_strength", "Estimator Strength",
     "Scales the whole predicted movement (100% = full)"),
    ("anchorSmoothingCard", "anchor_velocity_smoothing", "Estimator Smoothing",
     "Higher = steadier but slower to react (Smoothed / Adaptive modes). Separate from Aim Step Smoothing."),
    ("anchorAccelCard", "anchor_accel_comp", "Acceleration Compensation",
     "How much of the estimated acceleration is applied. 0 = velocity only"),
    ("anchorConfCard", "anchor_confidence_threshold", "Confidence Threshold",
     "Below this prediction confidence nothing is extrapolated"),
    ("anchorHistoryCard", "anchor_history_len", "Estimator History",
     "How many recent detections the motion estimate uses (acceleration needs 4 or more). Separate from the Aim Lead History."),
    ("anchorMaxDistCard", "anchor_max_distance_pct", "Maximum Prediction Distance",
     "Longest predicted movement, as a % of the FOV size. 0 = no limit"),
)

class _AimPointPreview(QWidget):
    """Live canvas: simulated ESP box with head/body zones and aim-point X mark."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(200)
        self._aim_part = "custom"
        self._head_h = 0.20   # fraction 0–1
        self._head_w = 0.38   # fraction 0–1
        self._body_w = 0.87   # fraction 0–1
        self._custom_y = 0.30  # fraction 0–1

    def setParams(self, aim_part: str, head_h_pct: float,
                  head_w_pct: float = None, body_w_pct: float = None,
                  custom_y_pct: float = None):
        self._aim_part = aim_part
        self._head_h = max(0.05, min(0.95, head_h_pct / 100.0))
        if head_w_pct is not None:
            self._head_w = max(0.05, min(1.0, head_w_pct / 100.0))
        if body_w_pct is not None:
            self._body_w = max(0.05, min(1.0, body_w_pct / 100.0))
        if custom_y_pct is not None:
            self._custom_y = max(0.0, min(1.0, custom_y_pct / 100.0))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()

        # background
        p.fillRect(0, 0, W, H, QColor(15, 15, 20))

        # full bounding box geometry (tall, centred)
        bw = max(40, int(W * 0.28))
        bh = int(H * 0.82)
        bx = (W - bw) // 2
        by = (H - bh) // 2
        head_px = int(bh * self._head_h)

        # narrowed zone widths
        hw = max(4, int(bw * self._head_w))
        ow = max(4, int(bw * self._body_w))
        hx = bx + (bw - hw) // 2   # head zone x
        ox = bx + (bw - ow) // 2   # body zone x

        # zone fills (show actual width)
        p.fillRect(hx, by,           hw, head_px,      QColor(80,  120, 220, 55))
        p.fillRect(ox, by + head_px, ow, bh - head_px, QColor(200, 120,  40, 45))

        # full corner-box (ESP style)
        cl = max(5, min(bw, bh) // 6)
        p.setPen(QPen(QColor(0, 220, 140), 2))
        for sx, sy, dx, dy in ((bx, by, 1, 1), (bx+bw, by, -1, 1),
                                (bx, by+bh, 1, -1), (bx+bw, by+bh, -1, -1)):
            p.drawLine(sx, sy + dy*cl, sx, sy)
            p.drawLine(sx, sy, sx + dx*cl, sy)

        # head / body divider
        p.setPen(QPen(QColor(140, 140, 200, 80), 1, Qt.PenStyle.DashLine))
        p.drawLine(bx, by + head_px, bx + bw, by + head_px)

        # aim-point position
        ax = bx + bw // 2
        if self._aim_part == "head":
            ay = by + head_px // 2
        elif self._aim_part == "body":
            ay = by + head_px + (bh - head_px) // 2
        elif self._aim_part == "custom":
            ay = by + int(bh * self._custom_y)

        # red X crosshair
        r = 6
        p.setPen(QPen(QColor(255, 50, 50), 2))
        p.drawLine(ax - r, ay - r, ax + r, ay + r)
        p.drawLine(ax + r, ay - r, ax - r, ay + r)

        # zone labels to the right of the box
        fnt = p.font()
        fnt.setPointSize(8)
        p.setFont(fnt)
        lx = bx + bw + 8
        p.setPen(QColor(100, 150, 230, 200))
        p.drawText(lx, by + head_px // 2 + 4, "Head")
        p.setPen(QColor(220, 140, 60, 200))
        p.drawText(lx, by + head_px + (bh - head_px) // 2 + 4, "Body")

        # mode label bottom-left
        fnt.setPointSize(7)
        p.setFont(fnt)
        p.setPen(QColor(160, 160, 160, 130))
        label = {"head": "Head aim", "body": "Body aim",
                 "custom": f"Custom ({int(self._custom_y*100)}%)"}.get(self._aim_part, self._aim_part)
        p.drawText(6, H - 5, label)

        p.end()


class _ArduinoConnectWorker(QThread):
    """Runs connect_arduino() off the GUI thread.

    connect_arduino() sleeps 2s (outside its own lock) waiting for the
    Leonardo's auto-restart-on-connect — safe to call from a background
    thread, the problem was purely that "Connect Arduino" invoked it
    synchronously on the GUI thread, freezing the whole UI for those 2s
    on every click.
    """

    finishedResult = pyqtSignal(bool)  # ok

    def __init__(self, com_port: str, baud_rate: int = 115200, parent=None):
        super().__init__(parent)
        self._com_port = com_port
        self._baud_rate = baud_rate

    def run(self) -> None:
        try:
            from win_utils import connect_arduino
            ok = connect_arduino(self._com_port, self._baud_rate)
        except Exception:
            ok = False
        self.finishedResult.emit(ok)


class _TargetClassSelector(QWidget):
    """Dynamic multi-select checkbox list for `config.aim_target_class_ids`.

    Rebuilt from scratch whenever the loaded model's own class-name dict
    (`config._detect_class_names`, populated by
    `detection_semantics.sync_detection_class_names_from_backend()` on each
    model load/hot-swap) changes — the valid class IDs and names are
    entirely model-specific, so this can't be a static, hand-authored list
    of checkboxes the way every other card on this page is.

    One `SettingCard` row per class (class name as title, an empty-text
    `CheckBox` right-aligned in its control column via `hBoxLayout`) —
    reuses the exact component/layout every other row on this page already
    uses, rather than a hand-rolled left-aligned checkbox stack, so spacing
    and alignment matches the rest of Target Area Settings instead of
    looking like a different control.

    Hidden entirely for a single-class (or nameless) model — there's
    nothing meaningful to multi-select when every detection is already the
    only class there is; the page hides this widget's own header card to
    match (see AimPage._loadFromConfig()), same "hidden rather than greyed
    out" precedent as the Humanization sub-sliders.
    """

    selectionChanged = pyqtSignal(list)  # emitted with the new aim_target_class_ids

    _ROW_HEIGHT = 60  # matches each row's own setFixedHeight() below

    def __init__(self, parent=None):
        super().__init__(parent)
        self._vbox = QVBoxLayout(self)
        self._vbox.setContentsMargins(0, 0, 0, 0)
        self._vbox.setSpacing(0)
        self._rows: dict[int, SettingCard] = {}
        self._checks: dict[int, CheckBox] = {}
        self._names_key: tuple | None = None
        self.setFixedHeight(0)
        self.setVisible(False)

    def refresh(self, class_names: dict | None, selected_ids: list) -> None:
        """Rebuild (only if the class set actually changed) and resync
        checked state from `selected_ids` (an empty list means every class
        is checked — see aim_target_class_ids's own "no restriction"
        semantics). Returns True while >= 2 classes are available (i.e.
        whether this widget — and the caller's header card — should show
        at all), False otherwise.

        The caller (AimPage._loadFromConfig()) must call
        targetAreaGroup.adjustSize() itself right after this returns —
        this widget cannot reliably make that happen on its own. It's a
        direct child of targetAreaGroup's own SettingCardGroup.cardLayout
        (an ExpandLayout, qfluentwidgets), which does NOT recompute the
        group's height from a child's sizeHint the normal Qt way — it
        only reacts to a live Resize *event* on that specific child via an
        installed event filter, and even then only nudges the group's
        height by that event's raw delta rather than recomputing it
        properly. Relying on that path (tried first) intermittently
        produced a group sized smaller than its actual content — this
        widget's own height is now set deterministically via
        setFixedHeight() (not sizeHint()/adjustSize(), which routes back
        through the same unreliable machinery), and the real fix is the
        caller invoking the proven, already-correct
        SettingCardGroup.adjustSize() (heightForWidth() + resize())
        directly instead of hoping the event filter propagates it."""
        names = class_names or {}
        key = tuple(sorted((int(k), str(v)) for k, v in names.items()))
        selected = {int(i) for i in (selected_ids or [])}

        if key == self._names_key:
            # Same class set as last time (the common case — this runs on
            # every ~1s live-config-sync tick) — just resync checked state,
            # e.g. after a preset/config load, without tearing down widgets.
            # Re-assert visibility every tick too (cheap, idempotent) rather
            # than trusting a single setVisible() call from the last rebuild
            # survives indefinitely — removes any chance of this widget
            # getting stuck hidden across ticks for a reason unrelated to
            # the class set itself.
            has_classes = len(names) >= 2
            self.setVisible(has_classes)
            for cid, box in self._checks.items():
                box.blockSignals(True)
                box.setChecked((not selected) or cid in selected)
                box.blockSignals(False)
            return has_classes

        self._names_key = key
        for row in self._rows.values():
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()
        self._checks.clear()

        if len(names) < 2:
            # A single-class (or nameless) model has nothing to multi-select.
            self.setFixedHeight(0)
            self.setVisible(False)
            return False

        self.setVisible(True)
        for cid in sorted(names.keys()):
            row = SettingCard(FluentIcon.PEOPLE, f"{names[cid]}  (#{cid})", "", self)
            # SettingCard defaults to a 50px fixed height for a no-content
            # row (70px only when a description is set) — noticeably
            # thinner than every other row on this page, which all have a
            # description. There's nothing meaningful to put in this row's
            # content, so raise the fixed height directly instead.
            row.setFixedHeight(self._ROW_HEIGHT)
            box = CheckBox("", row)
            box.setChecked((not selected) or cid in selected)
            box.stateChanged.connect(self._onCheckChanged)
            row.hBoxLayout.addWidget(box, 0, Qt.AlignmentFlag.AlignRight)
            row.hBoxLayout.addSpacing(16)
            self._vbox.addWidget(row)
            self._rows[cid] = row
            self._checks[cid] = box
        # Deterministic total height — see this method's own docstring for
        # why this doesn't rely on sizeHint()/adjustSize() at all.
        self.setFixedHeight(len(self._rows) * self._ROW_HEIGHT)
        return True

    def _onCheckChanged(self, _state) -> None:
        all_ids = sorted(self._checks.keys())
        checked = sorted(cid for cid, box in self._checks.items() if box.isChecked())
        if not checked:
            # Refuse to let every class be unchecked — that would silently
            # mean "no valid targets at all" with no visual indicator why
            # detection stopped working. Re-check whichever box the user
            # just unchecked instead.
            sender = self.sender()
            if sender is not None:
                sender.blockSignals(True)
                sender.setChecked(True)
                sender.blockSignals(False)
            return
        # All classes checked is the canonical "no restriction" empty list —
        # keeps a model swap to one with MORE classes than were enumerated
        # here from silently excluding a class the user never saw.
        self.selectionChanged.emit([] if len(checked) == len(all_ids) else checked)


class AimPage(BasePage):
    """Aim Assist Settings Page"""

    def __init__(self, parent=None):
        super().__init__("tab_aim_control", parent)
        self._config = None
        self._isLoadingConfig = False
        self._isArduinoConnected = False
        self._arduinoConnectWorker: _ArduinoConnectWorker | None = None
        self._isXboxConnected = False
        self._view = 'aim'                    # 'aim' | 'experimental' (segmented tab at the top of the page)
        self._wanted: dict = {}               # group -> visibility its own rules want (before the tab gate)
        self._initWidgets()
        self._initExperimentalWidgets()
        self._initLayout()
        self._connectSignals()
        self._markAdvancedCards()
        self.addAdvancedSwitch()

    def setConfig(self, config):
        """Sets Config instance and loads values"""
        self._config = config
        self._loadFromConfig()

    def _initWidgets(self):
        """Initializes all controls"""

        # === General (Aim Part + Move Method) ===
        self.generalGroup = SettingCardGroup(t("general_params"), self.scrollWidget)

        self.aimPartCombo = ComboBox()
        self.aimPartCombo.addItems([t("head"), t("body"), t("custom", "Custom")])
        self.aimPartCombo.setMinimumWidth(120)
        self.aimPartCard = SettingCard(
            FluentIcon.PEOPLE,
            t("aim_part"),
            "",
            self.generalGroup
        )
        self.aimPartCard.hBoxLayout.addWidget(self.aimPartCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.aimPartCard.hBoxLayout.addSpacing(16)

        self.mouseMoveCombo = ComboBox()
        self.mouseMoveCombo.addItems(["ddxoft", "mouse_event", "sendinput", "arduino", "makcu", "xbox", "vigem_network"])
        self.mouseMoveCombo.setMinimumWidth(150)
        self.mouseMoveCard = SettingCard(
            FluentIcon.FINGERPRINT,
            t("mouse_move_method"),
            "",
            self.generalGroup
        )
        self.mouseMoveCard.hBoxLayout.addWidget(self.mouseMoveCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.mouseMoveCard.hBoxLayout.addSpacing(16)

        self.aimStartDelayCard = SliderSpinCard(
            FluentIcon.STOP_WATCH,
            t("aim_start_delay", "Aim Delay"),
            0, AIM_START_DELAY_MAX_MS,
            suffix="ms",
            description=t("aim_start_delay_desc", "Wait this long after aiming engages before the mouse starts moving (0 = instant)"),
            parent=self.generalGroup
        )

        # === Arduino Settings ===
        self.arduinoGroup = SettingCardGroup("Arduino", self.scrollWidget)

        self.comPortCombo = ComboBox()
        self.comPortCombo.setMinimumWidth(120)
        self.comPortCombo.addItem(t("no_com_port"))
        self._refreshComPorts()

        self.comRefreshBtn = PushButton(t("refresh"))
        self.comRefreshBtn.setFixedWidth(80)

        self.comPortCard = SettingCard(
            FluentIcon.CONNECT,
            t("arduino_com_port"),
            "",
            self.arduinoGroup
        )
        self.comPortCard.hBoxLayout.addWidget(self.comPortCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.comPortCard.hBoxLayout.addWidget(self.comRefreshBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.comPortCard.hBoxLayout.addSpacing(16)

        self.arduinoBaudCombo = ComboBox()
        self.arduinoBaudCombo.addItems(["115200", "500000", "1000000", "2000000", "4000000"])
        self.arduinoBaudCombo.setMinimumWidth(120)
        self.arduinoBaudCard = SettingCard(
            FluentIcon.SPEED_HIGH,
            t("arduino_baud_rate", "Baud Rate"),
            t("arduino_baud_rate_desc", "⚠ Must match the baud rate in your Arduino sketch"),
            self.arduinoGroup
        )
        self.arduinoBaudCard.hBoxLayout.addWidget(self.arduinoBaudCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.arduinoBaudCard.hBoxLayout.addSpacing(16)

        self.connectionLabel = BodyLabel(t("disconnected"))
        self.connectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
        self.connectionCard = SettingCard(
            FluentIcon.WIFI,
            t("connected") + " / " + t("disconnected"),
            "",
            self.arduinoGroup
        )
        self.connectionCard.hBoxLayout.addWidget(self.connectionLabel, 0, Qt.AlignmentFlag.AlignRight)
        self.connectionCard.hBoxLayout.addSpacing(16)

        self.arduinoConnectBtn = PushButton(t("arduino_connect"))
        self.arduinoConnectBtn.setFixedWidth(120)
        self.arduinoConnectCard = SettingCard(
            FluentIcon.LINK,
            t("arduino_connect"),
            t("arduino_connect_desc"),
            self.arduinoGroup
        )
        self.arduinoConnectCard.hBoxLayout.addWidget(self.arduinoConnectBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.arduinoConnectCard.hBoxLayout.addSpacing(16)

        self.guideBtn = PushButton(t("arduino_guide"))
        self.guideCard = SettingCard(
            FluentIcon.BOOK_SHELF,
            t("arduino_guide"),
            "",
            self.arduinoGroup
        )
        self.guideCard.hBoxLayout.addWidget(self.guideBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.guideCard.hBoxLayout.addSpacing(16)

        self.spoofBtn = PushButton(t("spoof_device"))
        self.spoofCard = SettingCard(
            FluentIcon.VPN,
            t("spoof_device"),
            "",
            self.arduinoGroup
        )
        self.spoofCard.hBoxLayout.addWidget(self.spoofBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.spoofCard.hBoxLayout.addSpacing(16)

        self.verifySpoofBtn = PushButton(t("verify_spoof"))
        self.verifySpoofCard = SettingCard(
            FluentIcon.ACCEPT,
            t("verify_spoof"),
            "",
            self.arduinoGroup
        )
        self.verifySpoofCard.hBoxLayout.addWidget(self.verifySpoofBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.verifySpoofCard.hBoxLayout.addSpacing(16)

        self.testHeartBtn = PushButton(t("test_move_heart"))
        self.testHeartCard = SettingCard(
            FluentIcon.HEART,
            t("test_move_heart"),
            "",
            self.arduinoGroup
        )
        self.testHeartCard.hBoxLayout.addWidget(self.testHeartBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.testHeartCard.hBoxLayout.addSpacing(16)

        # === Xbox 360 Controller ===
        self.xboxGroup = SettingCardGroup("Xbox 360 Controller", self.scrollWidget)

        self.xboxSensitivityCard = SliderSpinCard(
            FluentIcon.SPEED_HIGH,
            t("xbox_sensitivity"),
            10, 500,
            suffix="%",
            description="",
            parent=self.xboxGroup
        )

        self.xboxDeadzoneCard = SliderSpinCard(
            FluentIcon.REMOVE,
            t("xbox_deadzone"),
            0, 50,
            suffix="%",
            description="",
            parent=self.xboxGroup
        )

        self.xboxConnectionLabel = BodyLabel(t("disconnected"))
        self.xboxConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
        self.xboxConnectionCard = SettingCard(
            FluentIcon.GAME,
            t("connected") + " / " + t("disconnected"),
            "",
            self.xboxGroup
        )
        self.xboxConnectionCard.hBoxLayout.addWidget(self.xboxConnectionLabel, 0, Qt.AlignmentFlag.AlignRight)
        self.xboxConnectionCard.hBoxLayout.addSpacing(16)

        self.xboxConnectBtn = PushButton(t("xbox_connect"))
        self.xboxConnectBtn.setFixedWidth(120)
        self.xboxConnectCard = SettingCard(
            FluentIcon.WIFI,
            t("xbox_connect"),
            t("xbox_connect_desc"),
            self.xboxGroup
        )
        self.xboxConnectCard.hBoxLayout.addWidget(self.xboxConnectBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.xboxConnectCard.hBoxLayout.addSpacing(16)

        # === ViGEm Network ===
        self.vigemNetGroup = SettingCardGroup("ViGEm Network", self.scrollWidget)

        self.vigemHostEdit = QLineEdit()
        self.vigemHostEdit.setPlaceholderText("192.168.1.100")
        self.vigemHostEdit.setMinimumWidth(160)
        self.vigemHostCard = SettingCard(FluentIcon.GLOBE, "Host", "IP or hostname of the PC running vigem-for-a-game", self.vigemNetGroup)
        self.vigemHostCard.hBoxLayout.addWidget(self.vigemHostEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemHostCard.hBoxLayout.addSpacing(16)

        self.vigemPortSpin = QSpinBox()
        self.vigemPortSpin.setRange(1, 65535)
        self.vigemPortSpin.setValue(5555)
        self.vigemPortSpin.setMinimumWidth(100)
        self.vigemPortCard = SettingCard(FluentIcon.CONNECT, "Port", "", self.vigemNetGroup)
        self.vigemPortCard.hBoxLayout.addWidget(self.vigemPortSpin, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemPortCard.hBoxLayout.addSpacing(16)

        self.vigemTokenEdit = QLineEdit()
        self.vigemTokenEdit.setEchoMode(QLineEdit.EchoMode.Password)
        self.vigemTokenEdit.setPlaceholderText("token")
        self.vigemTokenEdit.setMinimumWidth(160)
        self.vigemTokenCard = SettingCard(FluentIcon.FINGERPRINT, "Token", "Must match vigem app's Network API token", self.vigemNetGroup)
        self.vigemTokenCard.hBoxLayout.addWidget(self.vigemTokenEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemTokenCard.hBoxLayout.addSpacing(16)

        self.vigemSensitivitySpin = QDoubleSpinBox()
        self.vigemSensitivitySpin.setRange(0.1, 10.0)
        self.vigemSensitivitySpin.setSingleStep(0.1)
        self.vigemSensitivitySpin.setValue(1.0)
        self.vigemSensitivitySpin.setMinimumWidth(100)
        self.vigemSensitivityCard = SettingCard(FluentIcon.SPEED_HIGH, "Sensitivity", "Stick movement multiplier", self.vigemNetGroup)
        self.vigemSensitivityCard.hBoxLayout.addWidget(self.vigemSensitivitySpin, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemSensitivityCard.hBoxLayout.addSpacing(16)

        self.vigemInputDzSpin = QDoubleSpinBox()
        self.vigemInputDzSpin.setRange(0.0, 0.5)
        self.vigemInputDzSpin.setSingleStep(0.01)
        self.vigemInputDzSpin.setDecimals(2)
        self.vigemInputDzSpin.setMinimumWidth(100)
        self.vigemInputDzCard = SettingCard(
            FluentIcon.REMOVE,
            t("vigem_input_deadzone", "Input Dead Zone"),
            t("vigem_input_deadzone_desc", "Stick values below this fraction of full travel are ignored (jitter filter)"),
            self.vigemNetGroup)
        self.vigemInputDzCard.hBoxLayout.addWidget(self.vigemInputDzSpin, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemInputDzCard.hBoxLayout.addSpacing(16)

        self.vigemGameDzSpin = QDoubleSpinBox()
        self.vigemGameDzSpin.setRange(0.0, 0.5)
        self.vigemGameDzSpin.setSingleStep(0.01)
        self.vigemGameDzSpin.setDecimals(2)
        self.vigemGameDzSpin.setMinimumWidth(100)
        self.vigemGameDzCard = SettingCard(
            FluentIcon.SKIP_FORWARD,
            t("vigem_game_deadzone", "Game Dead Zone"),
            t("vigem_game_deadzone_desc", "The game's own inner stick dead zone; small corrections are pushed past it so they still register (0 = off)"),
            self.vigemNetGroup)
        self.vigemGameDzCard.hBoxLayout.addWidget(self.vigemGameDzSpin, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemGameDzCard.hBoxLayout.addSpacing(16)

        self.vigemReleaseSpin = QSpinBox()
        self.vigemReleaseSpin.setRange(10, 500)
        self.vigemReleaseSpin.setSuffix(" ms")
        self.vigemReleaseSpin.setMinimumWidth(100)
        self.vigemReleaseCard = SettingCard(
            FluentIcon.HISTORY,
            t("vigem_release_ms", "Stick Release Time"),
            t("vigem_release_ms_desc", "Recenter the stick this long after the last aim move, so it never keeps drifting"),
            self.vigemNetGroup)
        self.vigemReleaseCard.hBoxLayout.addWidget(self.vigemReleaseSpin, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemReleaseCard.hBoxLayout.addSpacing(16)

        self.vigemConnectBtn = PushButton("Connect")
        self.vigemConnectBtn.setFixedWidth(120)
        self.vigemConnectionLabel = BodyLabel("Disconnected")
        self.vigemConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
        self.vigemConnectCard = SettingCard(FluentIcon.WIFI, "Connection", "", self.vigemNetGroup)
        self.vigemConnectCard.hBoxLayout.addWidget(self.vigemConnectionLabel, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemConnectCard.hBoxLayout.addWidget(self.vigemConnectBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.vigemConnectCard.hBoxLayout.addSpacing(16)

        # === PID Parameters ===
        self.pidGroup = SettingCardGroup(t("aim_speed_pid"), self.scrollWidget)
        self.yReduceGroup = SettingCardGroup("Y-Axis Recoil Suppression", self.scrollWidget)

        # Nothing downstream actually clamps Kp — the P sliders just cap their
        # travel at the proven-stable 0.0-0.5 band by default. This toggle
        # re-maps that same slider travel to the full 0.0-1.0 range instead.
        self.pidUnsafeCard = SwitchSettingCard(
            FluentIcon.INFO,
            t("pid_unsafe_mode", "Unsafe Mode"),
            t("pid_unsafe_mode_desc", "Let the P (reaction speed) sliders be dragged past the proven-stable 0.50 cap, up to 1.00. Higher values can cause oscillation/overshoot — tune carefully."),
            parent=self.pidGroup
        )

        self.pidTimeNormCard = SwitchSettingCard(
            FluentIcon.HISTORY,
            t("pid_time_normalize", "Frame-Rate Independent PID"),
            t("pid_time_normalize_desc", "Scale the P and I response by elapsed time so aim speed stays the same when the inference FPS changes. Off keeps the original per-frame feel; identical at 60 FPS."),
            parent=self.pidGroup
        )

        self.pidAxisPivot = SegmentedWidget()
        self.pidAxisPivot.addItem(routeKey='x', text=t("horizontal_x"))
        self.pidAxisPivot.addItem(routeKey='y', text=t("vertical_y"))
        self.pidAxisPivot.setCurrentItem('x')
        self.pidAxisPivot.currentItemChanged.connect(self._onPidAxisChanged)

        self.pidStackedWidget = QStackedWidget()

        # Kp slider travel 0–100 maps to config 0.0–0.5 (the proven-stable band) by
        # default, or 0.0–1.0 with Unsafe Mode on — see _onPidChanged / _loadFromConfig
        # / _onPidUnsafeChanged, which swap the /200 vs /100 divisor and format_func
        # together so the displayed label always matches the effective gain.
        self.pidPxCard = SliderLabelCard(
            FluentIcon.SPEED_HIGH,
            t("reaction_speed_p"),
            0, 100,
            format_func=lambda v: f"{v/200:.2f}",
            parent=self.pidGroup
        )

        self.pidIxCard = SliderLabelCard(
            FluentIcon.SYNC,
            t("error_correction_i"),
            0, 100,
            format_func=lambda v: f"{v/100:.2f}",
            parent=self.pidGroup
        )

        self.pidDxCard = SliderLabelCard(
            FluentIcon.ALIGNMENT,
            t("stability_suppression_d"),
            0, 100,
            format_func=lambda v: f"{v/100:.2f}",
            parent=self.pidGroup
        )

        self.pidPyCard = SliderLabelCard(
            FluentIcon.SPEED_HIGH,
            t("reaction_speed_p"),
            0, 100,
            format_func=lambda v: f"{v/200:.2f}",
            parent=self.pidGroup
        )

        self.pidIyCard = SliderLabelCard(
            FluentIcon.SYNC,
            t("error_correction_i"),
            0, 100,
            format_func=lambda v: f"{v/100:.2f}",
            parent=self.pidGroup
        )

        self.pidDyCard = SliderLabelCard(
            FluentIcon.ALIGNMENT,
            t("stability_suppression_d"),
            0, 100,
            format_func=lambda v: f"{v/100:.2f}",
            parent=self.pidGroup
        )

        # Hard per-frame pixel cap on PID output, applied to both axes after
        # sub-pixel carry. Defaults to 85px (non-zero) even with no GUI
        # control previously exposing it — surfaced here so it's visible/
        # adjustable instead of silently capping every correction.
        self.maxMovePerFrameCard = SliderLabelCard(
            FluentIcon.CARE_DOWN_SOLID,
            "Max Move Per Frame",
            0, 500,
            format_func=lambda v: "Off" if v == 0 else f"{v} px",
            description="Hard cap on PID output per frame, both axes (0 = off)",
            parent=self.pidGroup
        )

        self.pidYReduceEnableCard = SwitchSettingCard(
            FluentIcon.CARE_UP_SOLID,
            t("aim_y_reduce_enable"),
            "",
            parent=self.yReduceGroup
        )

        self.pidYReduceDelayCard = SliderLabelCard(
            FluentIcon.STOP_WATCH,
            t("aim_y_reduce_delay"),
            0, 500,
            format_func=lambda v: f"{v/100:.2f} s",
            parent=self.yReduceGroup
        )

        self.pidYReduceFloorCard = SliderLabelCard(
            FluentIcon.CARE_DOWN_SOLID,
            "Y Floor",
            0, 100,
            format_func=lambda v: f"{v/100:.2f}",
            description="Min Y multiplier after ramp — 0.00 = full cut, 1.00 = no suppression",
            parent=self.yReduceGroup
        )

        self.pidYReduceRampCard = SliderLabelCard(
            FluentIcon.STOP_WATCH,
            "Y Ramp Window",
            0, 200,
            format_func=lambda v: f"{v/100:.2f} s",
            description="Time to fade 1.0 → floor after delay (0 = instant cut)",
            parent=self.yReduceGroup
        )

        self.pidYReduceSettleCard = SliderLabelCard(
            FluentIcon.ALIGNMENT,
            "Y Settle Threshold",
            0, 50,
            format_func=lambda v: "Off" if v == 0 else f"{v} px",
            description="Skip suppression while vertical error > this — waits until aim is settled (0 = off)",
            parent=self.yReduceGroup
        )

        self.pidYReduceVelCard = SliderLabelCard(
            FluentIcon.SPEED_MEDIUM,
            "Y Velocity Restore",
            0, 500,
            format_func=lambda v: "Off" if v == 0 else f"{v} px/s",
            description="Restore full Y tracking if target moves vertically faster than this (0 = off)",
            parent=self.yReduceGroup
        )

        # === Humanization ===
        # Post-processing layer applied to the final PID dx/dy, right before mouse
        # injection — see ai_aiming.py's apply_humanization() call site.
        self.humanizationGroup = SettingCardGroup(t("humanization", "Humanization"), self.scrollWidget)

        self.humanizationEnableCard = SwitchSettingCard(
            FluentIcon.PEOPLE,
            t("humanization_enabled", "Enable Humanization"),
            t("humanization_desc", "Perturb the final mouse output to look less robotic. Operates only on dx/dy — never touches detection or PID state."),
            parent=self.humanizationGroup
        )

        self.humanizationIntensityCard = SliderLabelCard(
            FluentIcon.SPEED_HIGH,
            t("humanization_intensity", "Intensity"),
            0, 100,
            format_func=lambda v: f"{v}%",
            description=t("humanization_intensity_desc", "0% = robotic precision, 100% = fully human-like. Scales every effect below."),
            slider_width=160,
            parent=self.humanizationGroup
        )

        self.humanizationMicroJitterCard = SwitchSettingCard(
            FluentIcon.MOVE,
            t("humanization_micro_jitter", "Micro-Jitter"),
            t("humanization_micro_jitter_desc", "Small zero-mean noise added to every move, scaled by movement size."),
            parent=self.humanizationGroup
        )

        self.humanizationMotionVariationCard = SwitchSettingCard(
            FluentIcon.SYNC,
            t("humanization_motion_variation", "Motion Variation"),
            t("humanization_motion_variation_desc", "Randomize output scale slightly each frame (mean-preserving, no drift)."),
            parent=self.humanizationGroup
        )

        self.humanizationSpeedShapingCard = SwitchSettingCard(
            FluentIcon.ZOOM_IN,
            t("humanization_speed_shaping", "Speed Shaping"),
            t("humanization_speed_shaping_desc", "Compress small corrections and pass through large movements unmodified, like human fine-motor control."),
            parent=self.humanizationGroup
        )

        self.humanizationMicroJitterIdleCard = SwitchSettingCard(
            FluentIcon.MOVE,
            t("humanization_micro_jitter_idle", "Apply While Aiming Idle"),
            t("humanization_micro_jitter_idle_desc", "Also apply Micro-Jitter's tremor while the aim key is held but no target is locked, instead of holding perfectly still."),
            parent=self.humanizationGroup
        )

        self.humanizationJitterBaseCard = SliderLabelCard(
            FluentIcon.MOVE,
            t("humanization_jitter_base", "Jitter Base"),
            0, 200,
            format_func=lambda v: f"{v/100:.2f} px",
            description=t("humanization_jitter_base_desc", "Minimum jitter amplitude added every frame, in pixels."),
            slider_width=160,
            parent=self.humanizationGroup
        )

        self.humanizationJitterScaleCard = SliderLabelCard(
            FluentIcon.MOVE,
            t("humanization_jitter_scale", "Jitter Scale"),
            0, 200,
            format_func=lambda v: f"{v/10:.1f}%",
            description=t("humanization_jitter_scale_desc", "Extra jitter added per pixel of movement, as % of movement size."),
            slider_width=160,
            parent=self.humanizationGroup
        )

        self.humanizationMotionVariationRangeCard = SliderLabelCard(
            FluentIcon.SYNC,
            t("humanization_motion_variation_range", "Variation Range"),
            0, 200,
            format_func=lambda v: f"±{v/10:.1f}%",
            description=t("humanization_motion_variation_range_desc", "Random output-scale range applied each frame (mean-preserving)."),
            slider_width=160,
            parent=self.humanizationGroup
        )

        self.humanizationSpeedShapingLowCard = SliderLabelCard(
            FluentIcon.ZOOM_IN,
            t("humanization_speed_shaping_low", "Fine-Control Threshold"),
            0, 100,
            format_func=lambda v: f"{v/5:.1f} px",
            description=t("humanization_speed_shaping_low_desc", "Movements below this size are compressed by the Low-Speed Factor."),
            slider_width=160,
            parent=self.humanizationGroup
        )

        self.humanizationSpeedShapingHighCard = SliderLabelCard(
            FluentIcon.ZOOM_OUT,
            t("humanization_speed_shaping_high", "Full-Speed Threshold"),
            0, 100,
            format_func=lambda v: f"{v/2:.1f} px",
            description=t("humanization_speed_shaping_high_desc", "Movements above this size pass through unmodified."),
            slider_width=160,
            parent=self.humanizationGroup
        )

        self.humanizationSpeedShapingLowFactorCard = SliderLabelCard(
            FluentIcon.FIT_PAGE,
            t("humanization_speed_shaping_low_factor", "Low-Speed Factor"),
            0, 100,
            format_func=lambda v: f"{v/100:.2f}",
            description=t("humanization_speed_shaping_low_factor_desc", "Magnitude scale applied to movements below the Fine-Control Threshold."),
            slider_width=160,
            parent=self.humanizationGroup
        )

        self.humanizationResetBtn = PushButton(t("humanization_reset", "Reset to Defaults"))
        self.humanizationResetBtn.setFixedWidth(160)
        self.humanizationResetCard = SettingCard(
            FluentIcon.ROTATE,
            t("humanization_reset", "Reset to Defaults"),
            t("humanization_reset_desc", "Reset the whole Humanization section — Intensity, every feature toggle and every fine-tuning value — back to default values."),
            self.humanizationGroup
        )
        self.humanizationResetCard.hBoxLayout.addWidget(self.humanizationResetBtn, 0)
        self.humanizationResetCard.hBoxLayout.addSpacing(16)

        # === Target Priority ===
        self.targetPriorityGroup = SettingCardGroup(t("target_priority", "Target Priority"), self.scrollWidget)

        self.targetPriorityModeCombo = ComboBox()
        self.targetPriorityModeCombo.addItems(["Distance", "Confidence", "Composite"])
        self.targetPriorityModeCombo.setMinimumWidth(130)
        self.targetPriorityModeCard = SettingCard(
            FluentIcon.PEOPLE,
            t("target_priority_mode", "Priority Mode"),
            t("target_priority_mode_desc", "How to select the best target"),
            self.targetPriorityGroup
        )
        self.targetPriorityModeCard.hBoxLayout.addWidget(self.targetPriorityModeCombo, 0)
        self.targetPriorityModeCard.hBoxLayout.addSpacing(16)

        self.targetPriorityWeightCard = SliderLabelCard(
            FluentIcon.CERTIFICATE,
            t("target_priority_confidence_weight", "Confidence Weight"),
            0, 100,
            format_func=lambda v: f"{v}%",
            description=t("target_priority_weight_desc", "Used in Composite mode only"),
            slider_width=160,
            parent=self.targetPriorityGroup
        )

        # Target proximity analysis (core/target_relations.py); Composite score + Anchor FOV persistence.
        _pt = _PROXIMITY_TEXT
        self.proximityEnableCard = SwitchSettingCard(
            FluentIcon.PEOPLE, t(_pt["proximityEnableCard"][0], _pt["proximityEnableCard"][1]),
            t(_pt["proximityEnableCard"][0] + "_desc", _pt["proximityEnableCard"][2]),
            parent=self.targetPriorityGroup)
        for _a, _ico, _lo, _hi, _fmt in (
                ("proximityStrengthCard", FluentIcon.SPEED_HIGH, 0, 100, lambda v: f"{v}%"),
                ("proximityCompeteCard", FluentIcon.ZOOM_IN, 100, 300, lambda v: f"{v}%"),
                ("proximityDwellCard", FluentIcon.HISTORY, 40, 500, lambda v: f"{v} ms")):
            setattr(self, _a, SliderLabelCard(
                _ico, t(_pt[_a][0], _pt[_a][1]), _lo, _hi, format_func=_fmt,
                description=t(_pt[_a][0] + "_desc", _pt[_a][2]), slider_width=160,
                parent=self.targetPriorityGroup))

        # === Target Tracking ===
        self.trackingGroup = SettingCardGroup(t("target_tracking", "Target Tracking"), self.scrollWidget)

        self.predictionEnableCard = SwitchSettingCard(
            FluentIcon.RINGER,
            t("prediction_enabled", "Aim Lead"),
            t("prediction_desc", "Aim slightly ahead of a moving target: extrapolates its position forward by the Aim Lead Horizon."),
            parent=self.trackingGroup
        )

        self.predictionHorizonCard = SliderLabelCard(
            FluentIcon.HISTORY,
            t("prediction_horizon", "Aim Lead Horizon"),
            5, 50,
            format_func=lambda v: f"{v} ms",
            label_width=55,
            parent=self.trackingGroup
        )

        self.predictionMaxVelCard = SliderLabelCard(
            FluentIcon.SPEED_HIGH,
            t("prediction_max_velocity", "Max Velocity Cap"),
            300, 8000,
            format_func=lambda v: f"{v} px/s",
            label_width=70,
            description=t("prediction_max_vel_desc", "Speeds above this only count as a detection jump when the motion is also inconsistent; steady fast motion keeps its lead"),
            parent=self.trackingGroup
        )

        self.predictionHistoryCard = SliderLabelCard(
            FluentIcon.HISTORY,
            t("prediction_history", "Aim Lead History"),
            2, 6,
            format_func=lambda v: str(v),
            description=t("prediction_history_desc", "How many recent detections the Aim Lead velocity estimate uses."),
            parent=self.trackingGroup
        )

        self.stickyLockCard = SwitchSettingCard(
            FluentIcon.PIN,
            t("sticky_lock_enabled", "Sticky Target Lock"),
            t("sticky_lock_desc", "Lock onto a target and hold aim across short detection gaps."),
            parent=self.trackingGroup
        )

        self.lockDecayCard = SliderLabelCard(
            FluentIcon.HISTORY,
            t("lock_persistence", "Lock Persistence"),
            0, 2000,
            format_func=lambda v: f"{v} ms",
            description=t("lock_persistence_desc", "How long aim is held after the target is lost before the lock is released (time-based, so it behaves the same at any inference FPS). Never longer than Lost Target Timeout."),
            label_width=55,
            parent=self.trackingGroup
        )

        for _attr, _key, _title, _desc, _icon, _lo, _hi, _suffix, _f, _sc, _d in _LOCK_CARDS:
            setattr(self, _attr, SliderSpinCard(
                getattr(FluentIcon, _icon), t(_key, _title), _lo, _hi, suffix=_suffix,
                description=t(_key + "_desc", _desc), parent=self.trackingGroup))

        self.kalmanEnableCard = SwitchSettingCard(
            FluentIcon.SPEED_HIGH,
            t("kalman_enabled_label", "Kalman Filter"),
            t("kalman_enabled_desc", "2D Kalman filter for aim-point smoothing."),
            parent=self.trackingGroup
        )

        self.kalmanProcessNoiseCard = SliderLabelCard(
            FluentIcon.MOVE,
            t("kalman_process_noise_label", "Process Noise"),
            1, 100,
            format_func=lambda v: f"{v / 100:.2f}",
            description=t("kalman_noise_desc", "Lower = smoother but slower to react"),
            slider_width=160,
            parent=self.trackingGroup
        )

        self.kalmanMeasNoiseCard = SliderLabelCard(
            FluentIcon.ALIGNMENT,
            t("kalman_meas_noise_label", "Measurement Noise"),
            1, 100,
            format_func=lambda v: f"{v / 100:.2f}",
            description=t("kalman_meas_noise_desc", _KALMAN_MEAS_NOISE_DESC),
            slider_width=160,
            parent=self.trackingGroup
        )

        self.camMotionCompCard = SwitchSettingCard(
            FluentIcon.GLOBE,
            t("cam_motion_comp_enabled", "Camera Motion Compensation"),
            t("cam_motion_comp_desc", "Subtract per-frame global scene shift (phase correlation) from aim error to cancel camera shake."),
            parent=self.trackingGroup
        )

        # === Target Area (shared by aim-point calculation and auto-fire hit zone) ===
        self.targetAreaGroup = SettingCardGroup(t("target_point_tracking", "Target Point Tracking"), self.scrollWidget)
        self.aimPreview = _AimPointPreview(self.targetAreaGroup)

        self.customYCard = SliderLabelCard(
            FluentIcon.MOVE,
            t("aim_custom_y_pct", "Custom Aim Y Position"),
            0, 100,
            format_func=lambda v: f"{v}%",
            description=t("aim_custom_y_desc", "0% = top of box, 100% = bottom. ~20% = head, ~60% = body."),
            slider_width=200,
            parent=self.targetAreaGroup
        )

        self.customSnapCard = SwitchSettingCard(
            FluentIcon.PIN,
            t("aim_custom_snap", "Snap to Nearest Part First"),
            t("aim_custom_snap_desc", "Custom only: aim at the closest part of the box first, then glide to the Custom point once the crosshair is inside it."),
            parent=self.targetAreaGroup
        )
        self.customSnapGlideCard = SliderLabelCard(
            FluentIcon.SPEED_HIGH,
            t("aim_custom_snap_glide", "Snap Glide Time"),
            0, 1000,
            format_func=lambda v: f"{v} ms",
            description=t("aim_custom_snap_glide_desc", "How long the aim point takes to move from the nearest part to the Custom point (0 = instantly)."),
            slider_width=180,
            parent=self.targetAreaGroup
        )
        self.customSnapInsetCard = SliderLabelCard(
            FluentIcon.FIT_PAGE,
            t("aim_custom_snap_inset", "Snap Inside Margin"),
            0, 100,
            format_func=lambda v: f"{v} px",
            description=t("aim_custom_snap_inset_desc", "How far inside the box edge the crosshair must be before the glide starts."),
            slider_width=180,
            parent=self.targetAreaGroup
        )

        self.headWidthCard = SliderLabelCard(
            FluentIcon.CONSTRACT,
            t("head_width_ratio"),
            10, 100,
            format_func=lambda v: f"{v}%",
            slider_width=200,
            parent=self.targetAreaGroup
        )

        self.headHeightCard = SliderLabelCard(
            FluentIcon.FIT_PAGE,
            t("head_height_ratio"),
            10, 100,
            format_func=lambda v: f"{v}%",
            description=t("body_height_note"),
            slider_width=200,
            parent=self.targetAreaGroup
        )

        self.bodyWidthCard = SliderLabelCard(
            FluentIcon.CONSTRACT,
            t("body_width_ratio"),
            10, 100,
            format_func=lambda v: f"{v}%",
            slider_width=200,
            parent=self.targetAreaGroup
        )

        self.adaptiveRatioCard = SwitchSettingCard(
            FluentIcon.FIT_PAGE,
            t("aim_adaptive_ratio_enabled", "Distance-Adaptive Ratio"),
            t("aim_adaptive_ratio_desc", "Scale head ratio inversely with box size — keeps head aim accurate from close to long range."),
            parent=self.targetAreaGroup
        )

        self.adaptiveRatioRefHCard = SliderLabelCard(
            FluentIcon.ZOOM_IN,
            t("aim_adaptive_ratio_ref_h", "Reference Box Height"),
            20, 200,
            format_func=lambda v: f"{v} px",
            description=t("aim_adaptive_ratio_ref_h_desc", "Box height (px) where head ratio is nominal. Match to your typical close-range target."),
            slider_width=180,
            parent=self.targetAreaGroup
        )

        self.postureAwareCard = SwitchSettingCard(
            FluentIcon.PEOPLE,
            t("aim_posture_aware_enabled", "Posture-Aware Targeting"),
            t("aim_posture_aware_desc", "Fall back to centre-mass when box is wider than tall (crouch / slide / prone)."),
            parent=self.targetAreaGroup
        )

        self.crouchAspectCard = SliderLabelCard(
            FluentIcon.CONSTRACT,
            t("aim_crouch_aspect_threshold", "Crouch Aspect Threshold"),
            80, 200,
            format_func=lambda v: f"{v / 100:.1f}×",
            description=t("aim_crouch_aspect_desc", "box_w / box_h above which player is treated as crouching. Default 1.2×."),
            slider_width=180,
            parent=self.targetAreaGroup
        )

        # Target class multi-select — header card + the dynamic checkbox
        # list itself. Both start hidden; _loadFromConfig() shows them only
        # once the loaded model actually reports >= 2 class names (see
        # _TargetClassSelector.refresh()'s return value).
        self.targetClassCard = SettingCard(
            FluentIcon.PEOPLE,
            t("aim_target_class_ids", "Target Classes"),
            t("aim_target_class_ids_desc",
              "Choose which detected classes count as a valid aim target (e.g. never aim at a teammate class). All checked = no restriction."),
            parent=self.targetAreaGroup
        )
        self.targetClassCard.setVisible(False)
        self.targetClassSelector = _TargetClassSelector(self.targetAreaGroup)

    def _initExperimentalWidgets(self):
        """Experimental tab: features that are off by default and may change or be removed."""
        self.experimentalGroup = SettingCardGroup(t("aim_experimental_group", "Experimental"), self.scrollWidget)

        self.experimentalNoteCard = SettingCard(
            FluentIcon.INFO,
            t("aim_experimental_note", "Experimental features"),
            t("aim_experimental_desc", "Off by default. They may change or be removed in a later version, and their feel is not yet verified in game."),
            self.experimentalGroup
        )

        self.arcCard = SwitchSettingCard(
            FluentIcon.ROTATE,
            t("aim_arc", "Lateral Arc"),
            t("aim_arc_desc", "Bow the approach to a target: each aim step is turned by a small angle that is zero at the start and at the target and largest in between."),
            parent=self.experimentalGroup
        )
        self.arcAngleCard = SliderLabelCard(
            FluentIcon.SPEED_HIGH,
            t("aim_arc_angle", "Arc Angle"),
            0, 45,
            format_func=lambda v: f"{v}\u00b0",
            description=t("aim_arc_angle_desc", "Largest turn of an aim step, reached halfway to the target. Larger = a wider bow and a slightly longer path."),
            slider_width=180,
            parent=self.experimentalGroup
        )
        self.arcSideCombo = ComboBox()
        self.arcSideCombo.addItems([t("aim_arc_side_random", "Random"), t("aim_arc_side_left", "Left"),
                                    t("aim_arc_side_right", "Right"), t("aim_arc_side_alternate", "Alternate")])
        self.arcSideCombo.setMinimumWidth(120)
        self.arcSideCard = SettingCard(
            FluentIcon.PEOPLE,
            t("aim_arc_side", "Arc Side"),
            t("aim_arc_side_desc", "Which side of the line to the target the path bows to. Random picks a side for each new lock; Alternate flips it each lock."),
            self.experimentalGroup
        )
        self.arcSideCard.hBoxLayout.addWidget(self.arcSideCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.arcSideCard.hBoxLayout.addSpacing(16)
        self.arcMinDistCard = SliderLabelCard(
            FluentIcon.FIT_PAGE,
            t("aim_arc_min_distance", "Minimum Distance"),
            0, 500,
            format_func=lambda v: f"{v} px",
            description=t("aim_arc_min_distance_desc", "A lock that starts closer than this to the target gets no arc."),
            slider_width=180,
            parent=self.experimentalGroup
        )

    # ──────────────────────────────────────────────
    # Aim | Experimental tab
    # ──────────────────────────────────────────────

    def _aimGroups(self):
        return (self.generalGroup, self.arduinoGroup, self.xboxGroup, self.vigemNetGroup, self.pidGroup,
                self.yReduceGroup, self.humanizationGroup, self.targetPriorityGroup, self.trackingGroup,
                self.mathGroup, self.recoilGroup, self.anchorEstGroup, self.targetAreaGroup)

    def _setGroupVisible(self, widget, visible: bool):
        """Aim groups keep their own visibility rules; the tab only gates them (the wanted state is remembered)."""
        self._wanted[widget] = bool(visible)
        widget.setVisible(bool(visible) and self._view == 'aim')

    def _applyView(self):
        aim = self._view == 'aim'
        for w in self._aimGroups():
            w.setVisible(self._wanted.get(w, True) and aim)
        self.experimentalGroup.setVisible(not aim)

    def _onViewChanged(self, key):
        self._view = 'experimental' if key == 'experimental' else 'aim'
        self._applyView()

    def _updateArcVisibility(self):
        on = self.arcCard.isChecked()
        for card in (self.arcAngleCard, self.arcSideCard, self.arcMinDistCard):
            card.setVisible(on)

    def _onArcChanged(self, checked):
        if self._config:
            self._config.aim_arc_enabled = bool(checked)
        self._updateArcVisibility()

    def _onArcAngleChanged(self, value):
        if self._config:
            self._config.aim_arc_max_angle_deg = float(value)

    def _onArcSideChanged(self, index):
        sides = ("random", "left", "right", "alternate")
        if self._config and not self._isLoadingConfig and 0 <= index < len(sides):
            self._config.aim_arc_side = sides[index]

    def _onArcMinDistChanged(self, value):
        if self._config:
            self._config.aim_arc_min_distance_px = int(value)

    def _initLayout(self):
        """Layout all controls"""
        # Segmented tab: "Aim" (every group below) | "Experimental" (features that are off by default).
        self.viewSwitchRow = QFrame(self.scrollWidget)
        _row = QHBoxLayout(self.viewSwitchRow)
        _row.setContentsMargins(0, 0, 0, 4)
        self.viewSegment = SegmentedWidget(self.viewSwitchRow)
        self.viewSegment.addItem(routeKey='aim', text=t("aim_view_aim", "Aim"))
        self.viewSegment.addItem(routeKey='experimental', text=t("aim_view_experimental", "Experimental"))
        self.viewSegment.setCurrentItem('aim')
        _row.addWidget(self.viewSegment, 0, Qt.AlignmentFlag.AlignLeft)
        _row.addStretch(1)
        self.addContent(self.viewSwitchRow)

        # General
        self.generalGroup.addSettingCard(self.aimPartCard)
        self.generalGroup.addSettingCard(self.mouseMoveCard)
        self.generalGroup.addSettingCard(self.aimStartDelayCard)
        self.addContent(self.generalGroup)

        # Arduino
        self.arduinoGroup.addSettingCard(self.comPortCard)
        self.arduinoGroup.addSettingCard(self.arduinoBaudCard)
        self.arduinoGroup.addSettingCard(self.connectionCard)
        self.arduinoGroup.addSettingCard(self.arduinoConnectCard)
        self.arduinoGroup.addSettingCard(self.guideCard)
        self.arduinoGroup.addSettingCard(self.spoofCard)
        self.arduinoGroup.addSettingCard(self.verifySpoofCard)
        self.arduinoGroup.addSettingCard(self.testHeartCard)
        self.addContent(self.arduinoGroup)
        self._setGroupVisible(self.arduinoGroup, False)

        # Xbox
        self.xboxGroup.addSettingCard(self.xboxSensitivityCard)
        self.xboxGroup.addSettingCard(self.xboxDeadzoneCard)
        self.xboxGroup.addSettingCard(self.xboxConnectionCard)
        self.xboxGroup.addSettingCard(self.xboxConnectCard)
        self.addContent(self.xboxGroup)
        self._setGroupVisible(self.xboxGroup, False)

        # ViGEm Network
        self.vigemNetGroup.addSettingCard(self.vigemHostCard)
        self.vigemNetGroup.addSettingCard(self.vigemPortCard)
        self.vigemNetGroup.addSettingCard(self.vigemTokenCard)
        self.vigemNetGroup.addSettingCard(self.vigemSensitivityCard)
        self.vigemNetGroup.addSettingCard(self.vigemInputDzCard)
        self.vigemNetGroup.addSettingCard(self.vigemGameDzCard)
        self.vigemNetGroup.addSettingCard(self.vigemReleaseCard)
        self.vigemNetGroup.addSettingCard(self.vigemConnectCard)
        self.addContent(self.vigemNetGroup)
        self._setGroupVisible(self.vigemNetGroup, False)

        # PID - tabbed X/Y layout
        pivotWidget = QWidget()
        pivotLayout = QHBoxLayout(pivotWidget)
        pivotLayout.setContentsMargins(16, 8, 16, 8)
        pivotLayout.addWidget(self.pidAxisPivot)
        pivotLayout.addStretch(1)

        self.pidXPage = QWidget()
        xPageLayout = QVBoxLayout(self.pidXPage)
        xPageLayout.setContentsMargins(0, 0, 0, 0)
        xPageLayout.setSpacing(0)
        xPageLayout.addWidget(self.pidPxCard)
        xPageLayout.addWidget(self.pidIxCard)
        xPageLayout.addWidget(self.pidDxCard)
        xPageLayout.addStretch(1)

        self.pidYPage = QWidget()
        yPageLayout = QVBoxLayout(self.pidYPage)
        yPageLayout.setContentsMargins(0, 0, 0, 0)
        yPageLayout.setSpacing(0)
        yPageLayout.addWidget(self.pidPyCard)
        yPageLayout.addWidget(self.pidIyCard)
        yPageLayout.addWidget(self.pidDyCard)
        yPageLayout.addStretch(1)

        self.pidStackedWidget.addWidget(self.pidXPage)
        self.pidStackedWidget.addWidget(self.pidYPage)

        self.pidGroup.addSettingCard(self.pidUnsafeCard)
        self.pidGroup.addSettingCard(self.pidTimeNormCard)
        self.pidGroup.vBoxLayout.addWidget(pivotWidget)
        self.pidGroup.vBoxLayout.addWidget(self.pidStackedWidget)
        self.pidGroup.addSettingCard(self.maxMovePerFrameCard)
        self.addContent(self.pidGroup)

        # Y-Axis Recoil Suppression (separate group so X tab has no height gap)
        self.yReduceGroup.addSettingCard(self.pidYReduceEnableCard)
        self.yReduceGroup.addSettingCard(self.pidYReduceDelayCard)
        self.yReduceGroup.addSettingCard(self.pidYReduceFloorCard)
        self.yReduceGroup.addSettingCard(self.pidYReduceRampCard)
        self.yReduceGroup.addSettingCard(self.pidYReduceSettleCard)
        self.yReduceGroup.addSettingCard(self.pidYReduceVelCard)
        self.addContent(self.yReduceGroup)

        # Humanization
        self.humanizationGroup.addSettingCard(self.humanizationEnableCard)
        self.humanizationGroup.addSettingCard(self.humanizationIntensityCard)
        self.humanizationGroup.addSettingCard(self.humanizationMicroJitterCard)
        self.humanizationGroup.addSettingCard(self.humanizationJitterBaseCard)
        self.humanizationGroup.addSettingCard(self.humanizationJitterScaleCard)
        self.humanizationGroup.addSettingCard(self.humanizationMicroJitterIdleCard)
        self.humanizationGroup.addSettingCard(self.humanizationMotionVariationCard)
        self.humanizationGroup.addSettingCard(self.humanizationMotionVariationRangeCard)
        self.humanizationGroup.addSettingCard(self.humanizationSpeedShapingCard)
        self.humanizationGroup.addSettingCard(self.humanizationSpeedShapingLowCard)
        self.humanizationGroup.addSettingCard(self.humanizationSpeedShapingHighCard)
        self.humanizationGroup.addSettingCard(self.humanizationSpeedShapingLowFactorCard)
        self.humanizationGroup.addSettingCard(self.humanizationResetCard)
        self.addContent(self.humanizationGroup)

        # Target Priority
        self.targetPriorityGroup.addSettingCard(self.targetPriorityModeCard)
        self.targetPriorityGroup.addSettingCard(self.targetPriorityWeightCard)
        for _a in _PROXIMITY_TEXT:
            self.targetPriorityGroup.addSettingCard(getattr(self, _a))
        self.addContent(self.targetPriorityGroup)

        # Target Tracking
        self.trackingGroup.addSettingCard(self.predictionEnableCard)
        self.trackingGroup.addSettingCard(self.predictionHorizonCard)
        self.trackingGroup.addSettingCard(self.predictionMaxVelCard)
        self.trackingGroup.addSettingCard(self.predictionHistoryCard)
        self.trackingGroup.addSettingCard(self.stickyLockCard)
        self.trackingGroup.addSettingCard(self.lockDecayCard)
        for _attr, *_rest in _LOCK_CARDS:
            self.trackingGroup.addSettingCard(getattr(self, _attr))
        self.trackingGroup.addSettingCard(self.kalmanEnableCard)
        self.trackingGroup.addSettingCard(self.kalmanProcessNoiseCard)
        self.trackingGroup.addSettingCard(self.kalmanMeasNoiseCard)
        self.trackingGroup.addSettingCard(self.camMotionCompCard)
        self.addContent(self.trackingGroup)

        self.mathGroup = SettingCardGroup(t("aim_tuning_group", "Advanced Aim Tuning"), self.scrollWidget)
        self.predictionAdaptiveLeadCard = SwitchSettingCard(
            FluentIcon.SPEED_HIGH,
            t("prediction_adaptive_lead", "Adaptive Lead"),
            t("prediction_adaptive_lead_desc", "Stretch the time lead when the mouse is moving slowly"),
            parent=self.mathGroup,
        )
        self.captureTimestampsCard = SwitchSettingCard(
            FluentIcon.STOP_WATCH,
            t("prediction_capture_timestamps", "Capture Timestamps"),
            t("prediction_capture_timestamps_desc", "Time each sample by when its frame was captured, not when it was processed"),
            parent=self.mathGroup,
        )
        self.lsqFitCard = SwitchSettingCard(
            FluentIcon.MARKET,
            t("prediction_lsq_fit", "Least-Squares Velocity"),
            t("prediction_lsq_fit_desc", "Fit the speed through every point in the history, not just the oldest and newest"),
            parent=self.mathGroup,
        )
        self.velocityDeadzoneCard = SliderLabelCard(
            FluentIcon.REMOVE_FROM, t("prediction_velocity_deadzone", "Velocity Deadzone"),
            0, 300, format_func=lambda v: "Off" if v == 0 else f"{v} px/s",
            description=t("prediction_velocity_deadzone_desc", "Target speeds at or below this give no lead; faster ones are reduced by it. Filters out detection jitter on a standing target"),
            parent=self.mathGroup,
        )
        self.emaSmoothingCard = SwitchSettingCard(
            FluentIcon.SYNC,
            t("aim_ema_smoothing_enabled", "Aim Step Smoothing"),
            t("aim_ema_smoothing_desc", "Smooths each mouse step after the PID. Separate from Estimator Smoothing (Anchor Estimator)"),
            parent=self.mathGroup,
        )
        self.emaAmountCard = SliderLabelCard(
            FluentIcon.SYNC, t("aim_ema_smoothing", "Step Smoothing Response"),
            1, 100, format_func=lambda v: f"{v}%",
            description=t("aim_ema_smoothing_amount_desc", "How much of each new step is used. 100% = no smoothing; lower = smoother but slower to react"),
            parent=self.mathGroup,
        )
        self.aimXOffsetCard = SliderLabelCard(
            FluentIcon.MOVE, t("aim_x_offset_frac", "Aim X Offset"),
            -100, 100, format_func=lambda v: f"{v}%",
            description=t("aim_x_offset_frac_desc", "Shift the aim point sideways, as a % of the box width"),
            parent=self.mathGroup,
        )
        self.aimYOffsetCard = SliderLabelCard(
            FluentIcon.MOVE, t("aim_y_offset_frac", "Aim Y Offset"),
            -100, 100, format_func=lambda v: f"{v}%",
            description=t("aim_y_offset_frac_desc", "Shift the aim point up or down, as a % of the box height (positive = down)"),
            parent=self.mathGroup,
        )
        for card in (
            self.predictionAdaptiveLeadCard,
            self.captureTimestampsCard, self.lsqFitCard, self.velocityDeadzoneCard,
            self.emaSmoothingCard, self.emaAmountCard, self.aimXOffsetCard, self.aimYOffsetCard,
        ):
            self.mathGroup.addSettingCard(card)
        self.addContent(self.mathGroup)

        # === Recoil Pattern (core/recoil_pattern.py) ===
        self.recoilGroup = SettingCardGroup(t("recoil_group", "Recoil Pattern"), self.scrollWidget)

        def _rtext(attr):
            k, title, desc = _RECOIL_TEXT[attr]
            return t(k, title), t(k + "_desc", desc)
        _ti, _de = _rtext("recoilEnableCard")
        self.recoilEnableCard = SwitchSettingCard(FluentIcon.DOWN, _ti, _de, parent=self.recoilGroup)
        _ti, _de = _rtext("recoilStrengthCard")
        self.recoilStrengthCard = SliderLabelCard(FluentIcon.SPEED_HIGH, _ti, 0, 200, format_func=lambda v: f"{v}%",
                                                  description=_de, slider_width=160, parent=self.recoilGroup)
        _ti, _de = _rtext("recoilScaleCard")
        self.recoilScaleCard = SliderLabelCard(FluentIcon.ZOOM, _ti, 1, 1000, format_func=lambda v: f"{v / 10:.1f}",
                                               description=_de, slider_width=160, parent=self.recoilGroup)
        _ti, _de = _rtext("recoilOnTargetCard")
        self.recoilOnTargetCard = SwitchSettingCard(FluentIcon.PIN, _ti, _de, parent=self.recoilGroup)
        _ti, _de = _rtext("recoilNoTargetCard")
        self.recoilNoTargetCard = SwitchSettingCard(FluentIcon.VIEW, _ti, _de, parent=self.recoilGroup)
        _ti, _de = _rtext("recoilContextCard")
        self.recoilContextCard = SettingCard(FluentIcon.TAG, _ti, _de, self.recoilGroup)
        self.recoilContextLabel = CaptionLabel("—")
        self.recoilContextCard.hBoxLayout.addWidget(self.recoilContextLabel, 0)
        self.recoilContextCard.hBoxLayout.addSpacing(16)
        for _attr in _RECOIL_TEXT:
            self.recoilGroup.addSettingCard(getattr(self, _attr))
        self.addContent(self.recoilGroup)
        # Acceleration term of the Aim Lead (core/target_predictor.py), in the lead cards above
        self.predictionAccelCard = SliderLabelCard(
            FluentIcon.SPEED_HIGH, t("prediction_accel", "Lead Acceleration"), 0, 100,
            format_func=lambda v: "Off" if v == 0 else f"{v}%",
            description=t("prediction_accel_desc", "Also lead by how fast the target's speed is changing (strafe starts/reversals). Noise-gated: only counts when the motion clearly accelerates. Uses at least 6 history points."),
            slider_width=160, parent=self.mathGroup)
        self.mathGroup.addSettingCard(self.predictionAccelCard)

        # Anchor Estimator: the one home for the Inference page's Box Prediction tuning
        # (it used to live on the Inference page).
        self.anchorEstGroup = SettingCardGroup(t("anchor_estimator", "Anchor Estimator"), self.scrollWidget)
        _est = {a: (k, ti, de) for a, k, ti, de in _ANCHOR_EST_TEXT}

        def _et(attr):
            k, ti, de = _est[attr]
            return t(k, ti), t(k + "_desc", de)

        self.anchorModeCombo = ComboBox()
        self.anchorModeCombo.addItems([
            t("anchor_mode_velocity", "Velocity"),
            t("anchor_mode_smoothed", "Smoothed"),
            t("anchor_mode_adaptive", "Adaptive"),
        ])
        self.anchorModeCombo.setMinimumWidth(180)
        self.anchorModeCard = SettingCard(FluentIcon.ROBOT, *_et("anchorModeCard"), self.anchorEstGroup)
        self.anchorModeCard.hBoxLayout.addWidget(self.anchorModeCombo, 0)
        self.anchorModeCard.hBoxLayout.addSpacing(16)
        for attr, icon, lo, hi, suffix in (
                ("anchorStrengthCard", FluentIcon.SPEED_HIGH, 0, 150, "%"),
                ("anchorSmoothingCard", FluentIcon.SYNC, 0, 100, "%"),
                ("anchorAccelCard", FluentIcon.SPEED_HIGH, 0, 100, "%"),
                ("anchorConfCard", FluentIcon.CERTIFICATE, 0, 100, "%"),
                ("anchorHistoryCard", FluentIcon.HISTORY, 4, 12, ""),
                ("anchorMaxDistCard", FluentIcon.ZOOM, 0, 100, "%")):
            title, desc = _et(attr)
            setattr(self, attr, SliderSpinCard(icon, title, lo, hi, suffix=suffix, description=desc, parent=self.anchorEstGroup))
        for card in (self.anchorModeCard, self.anchorStrengthCard, self.anchorSmoothingCard, self.anchorAccelCard,
                     self.anchorConfCard, self.anchorHistoryCard, self.anchorMaxDistCard):
            self.anchorEstGroup.addSettingCard(card)
        self.addContent(self.anchorEstGroup)

        # Target Area (shared aim-point geometry + auto-fire hit zone)
        self.targetAreaGroup.addSettingCard(self.aimPreview)
        self.targetAreaGroup.addSettingCard(self.customYCard)
        self.targetAreaGroup.addSettingCard(self.customSnapCard)
        self.targetAreaGroup.addSettingCard(self.customSnapGlideCard)
        self.targetAreaGroup.addSettingCard(self.customSnapInsetCard)
        self.targetAreaGroup.addSettingCard(self.headWidthCard)
        self.targetAreaGroup.addSettingCard(self.headHeightCard)
        self.targetAreaGroup.addSettingCard(self.bodyWidthCard)
        self.targetAreaGroup.addSettingCard(self.adaptiveRatioCard)
        self.targetAreaGroup.addSettingCard(self.adaptiveRatioRefHCard)
        self.targetAreaGroup.addSettingCard(self.postureAwareCard)
        self.targetAreaGroup.addSettingCard(self.crouchAspectCard)
        self.targetAreaGroup.addSettingCard(self.targetClassCard)
        self.targetAreaGroup.addSettingCard(self.targetClassSelector)
        self.addContent(self.targetAreaGroup)

        # Experimental tab (hidden until the tab is selected)
        for card in (self.experimentalNoteCard, self.arcCard, self.arcAngleCard, self.arcSideCard, self.arcMinDistCard):
            self.experimentalGroup.addSettingCard(card)
        self.addContent(self.experimentalGroup)
        self.experimentalGroup.setVisible(False)

        self.scrollLayout.addStretch(1)

    def _markAdvancedCards(self):
        """Fine-tuning cards that only show with the global "Show advanced settings" switch
        (components/advanced.py). Their values are never touched; the page's own visibility
        rules keep working underneath."""
        self.markAdvancedAttrs(*"""
pidUnsafeCard pidTimeNormCard maxMovePerFrameCard pidYReduceDelayCard pidYReduceFloorCard
            pidYReduceRampCard pidYReduceSettleCard pidYReduceVelCard
            humanizationMicroJitterIdleCard humanizationJitterBaseCard humanizationJitterScaleCard
            humanizationMotionVariationRangeCard humanizationSpeedShapingLowCard
            humanizationSpeedShapingHighCard humanizationSpeedShapingLowFactorCard
            humanizationResetCard
            predictionMaxVelCard predictionHistoryCard kalmanProcessNoiseCard kalmanMeasNoiseCard
            headWidthCard headHeightCard bodyWidthCard adaptiveRatioRefHCard crouchAspectCard
            customSnapGlideCard customSnapInsetCard
            captureTimestampsCard lsqFitCard velocityDeadzoneCard predictionAccelCard
            emaSmoothingCard emaAmountCard
            anchorStrengthCard anchorSmoothingCard anchorAccelCard anchorConfCard anchorHistoryCard anchorMaxDistCard
            proximityCompeteCard proximityDwellCard
            lostTimeoutCard minLockCard switchThresholdCard reacquireRadiusCard trackConfCard
            """.split())

    def _connectSignals(self):
        """Connect signals"""
        # General
        self.aimPartCombo.currentIndexChanged.connect(self._onAimPartChanged)
        self.mouseMoveCombo.currentTextChanged.connect(self._onMouseMoveChanged)
        self.aimStartDelayCard.valueChanged.connect(self._onAimStartDelayChanged)

        # Arduino
        self.comRefreshBtn.clicked.connect(self._refreshComPorts)
        self.comPortCombo.currentTextChanged.connect(self._onComPortChanged)
        self.arduinoConnectBtn.clicked.connect(self._onArduinoConnectToggle)
        self.guideBtn.clicked.connect(self._onOpenGuide)
        self.spoofBtn.clicked.connect(self._onSpoofDevice)
        self.verifySpoofBtn.clicked.connect(self._onVerifySpoof)
        self.testHeartBtn.clicked.connect(self._onTestHeart)
        self.arduinoBaudCombo.currentTextChanged.connect(self._onArduinoBaudChanged)

        # Xbox
        self.xboxSensitivityCard.valueChanged.connect(self._onXboxSensitivityChanged)
        self.xboxDeadzoneCard.valueChanged.connect(self._onXboxDeadzoneChanged)
        self.xboxConnectBtn.clicked.connect(self._onXboxConnectToggle)

        # ViGEm Network
        self.vigemHostEdit.editingFinished.connect(self._onVigemHostChanged)
        self.vigemPortSpin.valueChanged.connect(self._onVigemPortChanged)
        self.vigemTokenEdit.editingFinished.connect(self._onVigemTokenChanged)
        self.vigemSensitivitySpin.valueChanged.connect(self._onVigemSensitivityChanged)
        self.vigemInputDzSpin.valueChanged.connect(lambda v: self._onVigemNumberChanged('vigem_net_input_deadzone', float(v)))
        self.vigemGameDzSpin.valueChanged.connect(lambda v: self._onVigemNumberChanged('vigem_net_game_deadzone', float(v)))
        self.vigemReleaseSpin.valueChanged.connect(lambda v: self._onVigemNumberChanged('vigem_net_release_ms', int(v)))
        self.vigemConnectBtn.clicked.connect(self._onVigemConnectToggle)

        # PID
        self.pidUnsafeCard.checkedChanged.connect(self._onPidUnsafeChanged)
        self.pidTimeNormCard.checkedChanged.connect(self._onPidTimeNormChanged)
        self.pidPxCard.valueChanged.connect(lambda v: self._onPidChanged('pid_kp_x', v))
        self.pidIxCard.valueChanged.connect(lambda v: self._onPidChanged('pid_ki_x', v))
        self.pidDxCard.valueChanged.connect(lambda v: self._onPidChanged('pid_kd_x', v))
        self.pidPyCard.valueChanged.connect(lambda v: self._onPidChanged('pid_kp_y', v))
        self.pidIyCard.valueChanged.connect(lambda v: self._onPidChanged('pid_ki_y', v))
        self.pidDyCard.valueChanged.connect(lambda v: self._onPidChanged('pid_kd_y', v))
        self.maxMovePerFrameCard.valueChanged.connect(
            lambda v: setattr(self._config, 'max_move_per_frame_px', float(v)) if self._config else None)
        self.pidYReduceEnableCard.checkedChanged.connect(lambda checked: self._onPidChanged('aim_y_reduce_enabled', checked, is_bool=True))
        self.pidYReduceEnableCard.checkedChanged.connect(lambda _c: self._updateAimTuningVisibility())
        self.pidYReduceDelayCard.valueChanged.connect(lambda v: self._onPidChanged('aim_y_reduce_delay', v))
        self.pidYReduceFloorCard.valueChanged.connect(lambda v: self._onPidChanged('aim_y_reduce_floor', v))
        self.pidYReduceRampCard.valueChanged.connect(lambda v: self._onPidChanged('aim_y_reduce_ramp', v))
        self.pidYReduceSettleCard.valueChanged.connect(
            lambda v: setattr(self._config, 'aim_y_reduce_settle_px', float(v)) if self._config else None)
        self.pidYReduceVelCard.valueChanged.connect(
            lambda v: setattr(self._config, 'aim_y_vel_restore_px_s', float(v)) if self._config else None)

        # Humanization
        self.humanizationEnableCard.checkedChanged.connect(self._onHumanizationEnableChanged)
        self.humanizationIntensityCard.valueChanged.connect(self._onHumanizationIntensityChanged)
        self.humanizationMicroJitterCard.checkedChanged.connect(self._onHumanizationMicroJitterChanged)
        self.humanizationMotionVariationCard.checkedChanged.connect(self._onHumanizationMotionVariationChanged)
        self.humanizationSpeedShapingCard.checkedChanged.connect(self._onHumanizationSpeedShapingChanged)
        self.humanizationMicroJitterIdleCard.checkedChanged.connect(self._onHumanizationMicroJitterIdleChanged)
        self.humanizationJitterBaseCard.valueChanged.connect(self._onHumanizationJitterBaseChanged)
        self.humanizationJitterScaleCard.valueChanged.connect(self._onHumanizationJitterScaleChanged)
        self.humanizationMotionVariationRangeCard.valueChanged.connect(self._onHumanizationMotionVariationRangeChanged)
        self.humanizationSpeedShapingLowCard.valueChanged.connect(self._onHumanizationSpeedShapingLowChanged)
        self.humanizationSpeedShapingHighCard.valueChanged.connect(self._onHumanizationSpeedShapingHighChanged)
        self.humanizationSpeedShapingLowFactorCard.valueChanged.connect(self._onHumanizationSpeedShapingLowFactorChanged)
        self.humanizationResetBtn.clicked.connect(self._onHumanizationResetClicked)

        # Target Priority
        self.targetPriorityModeCombo.currentTextChanged.connect(self._onTargetPriorityModeChanged)
        self.targetPriorityWeightCard.valueChanged.connect(self._onTargetPriorityWeightChanged)
        self.proximityEnableCard.checkedChanged.connect(self._onProximityEnableChanged)
        self.proximityStrengthCard.valueChanged.connect(lambda v: self._setCfgValue('proximity_strength', int(v)))
        self.proximityCompeteCard.valueChanged.connect(lambda v: self._setCfgValue('proximity_compete_pct', int(v)))
        self.proximityDwellCard.valueChanged.connect(lambda v: self._setCfgValue('proximity_dwell_ms', int(v)))

        # Target Tracking
        self.predictionEnableCard.checkedChanged.connect(self._onPredictionEnableChanged)
        self.predictionAdaptiveLeadCard.checkedChanged.connect(self._onAimMathChanged)
        self.captureTimestampsCard.checkedChanged.connect(self._onAimMathChanged)
        self.lsqFitCard.checkedChanged.connect(self._onAimMathChanged)
        self.predictionAccelCard.valueChanged.connect(self._onAimMathChanged)
        self.recoilEnableCard.checkedChanged.connect(self._onRecoilChanged)
        self.recoilStrengthCard.valueChanged.connect(self._onRecoilChanged)
        self.recoilScaleCard.valueChanged.connect(self._onRecoilChanged)
        self.recoilNoTargetCard.checkedChanged.connect(self._onRecoilChanged)
        self.recoilOnTargetCard.checkedChanged.connect(self._onRecoilChanged)
        self.velocityDeadzoneCard.valueChanged.connect(self._onAimMathChanged)
        self.emaSmoothingCard.checkedChanged.connect(self._onAimMathChanged)
        self.emaAmountCard.valueChanged.connect(self._onAimMathChanged)
        self.aimXOffsetCard.valueChanged.connect(self._onAimMathChanged)
        self.aimYOffsetCard.valueChanged.connect(self._onAimMathChanged)

        # Anchor Estimator
        self.anchorModeCombo.currentIndexChanged.connect(self._onAnchorModeChanged)
        self.anchorStrengthCard.valueChanged.connect(lambda v: self._setCfgValue('anchor_strength', v / 100.0))
        self.anchorSmoothingCard.valueChanged.connect(lambda v: self._setCfgValue('anchor_velocity_smoothing', v / 100.0))
        self.anchorAccelCard.valueChanged.connect(lambda v: self._setCfgValue('anchor_accel_comp', v / 100.0))
        self.anchorConfCard.valueChanged.connect(lambda v: self._setCfgValue('anchor_confidence_threshold', v / 100.0))
        self.anchorHistoryCard.valueChanged.connect(lambda v: self._setCfgValue('anchor_history_len', int(v)))
        self.anchorMaxDistCard.valueChanged.connect(lambda v: self._setCfgValue('anchor_max_distance_pct', float(v)))
        self.predictionHorizonCard.valueChanged.connect(self._onPredictionHorizonChanged)
        self.predictionMaxVelCard.valueChanged.connect(self._onPredictionMaxVelChanged)
        self.predictionHistoryCard.valueChanged.connect(self._onPredictionHistoryChanged)
        self.stickyLockCard.checkedChanged.connect(self._onStickyLockChanged)
        self.lockDecayCard.valueChanged.connect(self._onLockDecayChanged)
        for _attr, _k, _t, _d, _i, _lo, _hi, _sfx, _f, _sc, _def in _LOCK_CARDS:
            getattr(self, _attr).valueChanged.connect(
                lambda v, f=_f, sc=_sc: self._setCfgValue(f, int(v) if sc == 1 else v / sc))
        self.kalmanEnableCard.checkedChanged.connect(self._onKalmanEnableChanged)
        self.kalmanProcessNoiseCard.valueChanged.connect(self._onKalmanProcessNoiseChanged)
        self.kalmanMeasNoiseCard.valueChanged.connect(self._onKalmanMeasNoiseChanged)
        self.camMotionCompCard.checkedChanged.connect(self._onCamMotionCompChanged)

        # Target Area
        self.headWidthCard.valueChanged.connect(self._onHeadWidthChanged)
        self.headHeightCard.valueChanged.connect(self._onHeadHeightChanged)
        self.bodyWidthCard.valueChanged.connect(self._onBodyWidthChanged)
        self.customYCard.valueChanged.connect(self._onCustomYChanged)
        self.viewSegment.currentItemChanged.connect(self._onViewChanged)
        self.arcCard.checkedChanged.connect(self._onArcChanged)
        self.arcAngleCard.valueChanged.connect(self._onArcAngleChanged)
        self.arcSideCombo.currentIndexChanged.connect(self._onArcSideChanged)
        self.arcMinDistCard.valueChanged.connect(self._onArcMinDistChanged)
        self.customSnapCard.checkedChanged.connect(self._onCustomSnapChanged)
        self.customSnapGlideCard.valueChanged.connect(self._onCustomSnapGlideChanged)
        self.customSnapInsetCard.valueChanged.connect(self._onCustomSnapInsetChanged)
        self.adaptiveRatioCard.checkedChanged.connect(self._onAdaptiveRatioChanged)
        self.adaptiveRatioRefHCard.valueChanged.connect(self._onAdaptiveRatioRefHChanged)
        self.postureAwareCard.checkedChanged.connect(self._onPostureAwareChanged)
        self.crouchAspectCard.valueChanged.connect(self._onCrouchAspectChanged)
        self.targetClassSelector.selectionChanged.connect(self._onTargetClassSelectionChanged)

    def _loadFromConfig(self):
        """Load values from Config"""
        if not self._config:
            return
        self._isLoadingConfig = True
        try:
            # General
            aim_parts = ["head", "body", "custom"]
            part = self._config.aim_part if self._config.aim_part in aim_parts else "custom"
            self.aimPartCombo.setCurrentIndex(aim_parts.index(part))
            self._updateTargetAreaVisibility(part)

            mouse_methods = ["ddxoft", "mouse_event", "sendinput", "arduino", "makcu", "xbox", "vigem_network"]
            if self._config.mouse_move_method in mouse_methods:
                self.mouseMoveCombo.setCurrentIndex(mouse_methods.index(self._config.mouse_move_method))

            self._updateMethodGroupVisibility(self._config.mouse_move_method)
            self.aimStartDelayCard.setValue(int(getattr(self._config, 'aim_start_delay_ms', 0)))

            # Arduino
            if self._config.arduino_com_port:
                idx = self.comPortCombo.findText(self._config.arduino_com_port)
                if idx >= 0:
                    self.comPortCombo.setCurrentIndex(idx)
                elif self.comPortCombo.count() > 1:
                    self.comPortCombo.setCurrentIndex(1)
            elif self.comPortCombo.count() > 1:
                self.comPortCombo.setCurrentIndex(1)

            arduino_baud = str(getattr(self._config, 'arduino_baud_rate', 115200))
            if self.arduinoBaudCombo.findText(arduino_baud) < 0:
                arduino_baud = "115200"
            self.arduinoBaudCombo.setCurrentText(arduino_baud)
            self._updateArduinoConnectionStatus()

            # Xbox
            self.xboxSensitivityCard.setValue(int(round(getattr(self._config, 'xbox_sensitivity', 1.0) * 100)))
            self.xboxDeadzoneCard.setValue(int(round(getattr(self._config, 'xbox_deadzone', 0.05) * 100)))
            self._applyXboxSettings()
            self._updateXboxConnectionStatus()

            # ViGEm Network
            self.vigemHostEdit.setText(str(getattr(self._config, 'vigem_net_host', '') or ''))
            self.vigemPortSpin.setValue(int(getattr(self._config, 'vigem_net_port', 5555)))
            self.vigemTokenEdit.setText(str(getattr(self._config, 'vigem_net_token', '') or ''))
            self.vigemSensitivitySpin.setValue(float(getattr(self._config, 'vigem_net_sensitivity', 1.0)))
            for _spin, _attr, _default, _conv in (
                    (self.vigemInputDzSpin, 'vigem_net_input_deadzone', 0.02, float),
                    (self.vigemGameDzSpin, 'vigem_net_game_deadzone', 0.0, float),
                    (self.vigemReleaseSpin, 'vigem_net_release_ms', 50, int)):
                _spin.blockSignals(True)
                _spin.setValue(_conv(getattr(self._config, _attr, _default)))
                _spin.blockSignals(False)
            self._updateVigemConnectionStatus()

            # PID — Kp sliders are scaled x200 normally (slider 0–100 → config
            # 0.0–0.5) or x100 with Unsafe Mode on (→ config 0.0–1.0); clamped
            # to the slider max so a saved value keeps its exact effective gain.
            self.pidUnsafeCard.setChecked(bool(getattr(self._config, 'pid_unsafe_mode', False)))
            self.pidTimeNormCard.setChecked(bool(getattr(self._config, 'pid_time_normalize', False)))
            self._applyPidKpFormat(self.pidUnsafeCard.isChecked())
            kp_divisor = self._pidKpDivisor()
            self.pidPxCard.setValue(min(100, int(round(self._config.pid_kp_x * kp_divisor))))
            self.pidIxCard.setValue(int(round(self._config.pid_ki_x * 100)))
            self.pidDxCard.setValue(int(round(self._config.pid_kd_x * 100)))
            self.pidPyCard.setValue(min(100, int(round(self._config.pid_kp_y * kp_divisor))))
            self.pidIyCard.setValue(int(round(self._config.pid_ki_y * 100)))
            self.pidDyCard.setValue(int(round(self._config.pid_kd_y * 100)))
            self.maxMovePerFrameCard.setValue(min(500, max(0, int(getattr(self._config, 'max_move_per_frame_px', 85.0)))))
            self.pidYReduceEnableCard.setChecked(getattr(self._config, 'aim_y_reduce_enabled', False))
            self.pidYReduceDelayCard.setValue(int(round(getattr(self._config, 'aim_y_reduce_delay', 0.6) * 100)))
            self.pidYReduceFloorCard.setValue(int(round(getattr(self._config, 'aim_y_reduce_floor', 0.0) * 100)))
            self.pidYReduceRampCard.setValue(int(round(getattr(self._config, 'aim_y_reduce_ramp', 0.0) * 100)))
            self.pidYReduceSettleCard.setValue(int(getattr(self._config, 'aim_y_reduce_settle_px', 0.0)))
            self.pidYReduceVelCard.setValue(int(getattr(self._config, 'aim_y_vel_restore_px_s', 0.0)))

            # Humanization
            self._loadHumanizationFromConfig()

            # Target Priority
            mode_map = {"distance": "Distance", "confidence": "Confidence", "composite": "Composite"}
            mode_text = mode_map.get(str(getattr(self._config, 'target_priority_mode', 'distance')), "Distance")
            self.targetPriorityModeCombo.setCurrentText(mode_text)
            self.targetPriorityWeightCard.setValue(int(round(getattr(self._config, 'target_priority_confidence_weight', 0.5) * 100)))
            self.proximityEnableCard.setChecked(bool(getattr(self._config, 'proximity_enabled', False)))
            self.proximityStrengthCard.setValue(int(getattr(self._config, 'proximity_strength', 50)))
            self.proximityCompeteCard.setValue(int(getattr(self._config, 'proximity_compete_pct', 150)))
            self.proximityDwellCard.setValue(int(getattr(self._config, 'proximity_dwell_ms', 120)))

            # Target Tracking
            self.predictionEnableCard.setChecked(bool(getattr(self._config, 'prediction_enabled', False)))
            self.predictionHorizonCard.setValue(int(getattr(self._config, 'prediction_horizon_ms', 10.0)))
            self.predictionMaxVelCard.setValue(int(getattr(self._config, 'prediction_max_velocity', 1200.0)))
            self.predictionHistoryCard.setValue(int(getattr(self._config, 'prediction_history_len', 3)))
            self.stickyLockCard.setChecked(bool(getattr(self._config, 'sticky_lock_enabled', False)))
            self.lockDecayCard.setValue(int(getattr(self._config, 'lock_persistence_ms', 250)))
            for _attr, _k, _t, _d, _i, _lo, _hi, _sfx, _f, _sc, _def in _LOCK_CARDS:
                getattr(self, _attr).setValue(int(round(float(getattr(self._config, _f, _def)) * _sc)))

            kalman_on = bool(getattr(self._config, 'kalman_enabled', False))
            self.kalmanEnableCard.setChecked(kalman_on)
            self.kalmanProcessNoiseCard.setValue(int(round(getattr(self._config, 'kalman_process_noise', 0.01) * 100)))
            self.kalmanMeasNoiseCard.setValue(int(round(getattr(self._config, 'kalman_measurement_noise', 0.1) * 100)))

            cmc_on = bool(getattr(self._config, 'cam_motion_comp_enabled', False))
            self.camMotionCompCard.setChecked(cmc_on)

            self.predictionAdaptiveLeadCard.setChecked(bool(getattr(self._config, 'prediction_adaptive_lead', False)))
            self.captureTimestampsCard.setChecked(bool(getattr(self._config, 'prediction_capture_timestamps', False)))
            self.lsqFitCard.setChecked(bool(getattr(self._config, 'prediction_lsq_fit', False)))
            self.predictionAccelCard.setValue(int(getattr(self._config, 'prediction_accel_comp', 0)))
            self._loadRecoilFromConfig()
            self.velocityDeadzoneCard.setValue(int(float(getattr(self._config, 'prediction_velocity_deadzone_px_s', 0.0) or 0.0)))
            self.emaSmoothingCard.setChecked(bool(getattr(self._config, 'aim_ema_smoothing_enabled', False)))
            self.emaAmountCard.setValue(int(round(float(getattr(self._config, 'aim_ema_smoothing', 0.5)) * 100)))
            self.aimXOffsetCard.setValue(int(round(float(getattr(self._config, 'aim_x_offset_frac', 0.0)) * 100)))
            self.aimYOffsetCard.setValue(int(round(float(getattr(self._config, 'aim_y_offset_frac', 0.0)) * 100)))
            amode = str(getattr(self._config, 'anchor_mode', 'adaptive'))
            self.anchorModeCombo.setCurrentIndex(_ANCHOR_MODES.index(amode) if amode in _ANCHOR_MODES else 2)
            self.anchorStrengthCard.setValue(int(round(float(getattr(self._config, 'anchor_strength', 1.0)) * 100)))
            self.anchorSmoothingCard.setValue(int(round(float(getattr(self._config, 'anchor_velocity_smoothing', 0.4)) * 100)))
            self.anchorAccelCard.setValue(int(round(float(getattr(self._config, 'anchor_accel_comp', 0.35)) * 100)))
            self.anchorConfCard.setValue(int(round(float(getattr(self._config, 'anchor_confidence_threshold', 0.35)) * 100)))
            self.anchorHistoryCard.setValue(int(getattr(self._config, 'anchor_history_len', 6)))
            self.anchorMaxDistCard.setValue(int(round(float(getattr(self._config, 'anchor_max_distance_pct', 25.0)))))
            self._updateAimTuningVisibility()

            # Target Area
            self.customYCard.setValue(int(getattr(self._config, 'aim_custom_y_pct', 30.0)))
            self.arcCard.setChecked(bool(getattr(self._config, 'aim_arc_enabled', False)))
            self.arcAngleCard.setValue(int(round(float(getattr(self._config, 'aim_arc_max_angle_deg', 15.0)))))
            _sides = ("random", "left", "right", "alternate")
            _side = str(getattr(self._config, 'aim_arc_side', 'random'))
            self.arcSideCombo.setCurrentIndex(_sides.index(_side) if _side in _sides else 0)
            self.arcMinDistCard.setValue(int(getattr(self._config, 'aim_arc_min_distance_px', 40)))
            self._updateArcVisibility()
            self.customSnapCard.setChecked(bool(getattr(self._config, 'aim_custom_snap_enabled', False)))
            self.customSnapGlideCard.setValue(int(getattr(self._config, 'aim_custom_snap_glide_ms', 150)))
            self.customSnapInsetCard.setValue(int(getattr(self._config, 'aim_custom_snap_inset_px', 0)))
            self.headWidthCard.setValue(int(round(self._config.head_width_ratio * 100)))
            self.headHeightCard.setValue(int(round(self._config.head_height_ratio * 100)))
            self.bodyWidthCard.setValue(int(round(self._config.body_width_ratio * 100)))
            adaptive_on = bool(getattr(self._config, 'aim_adaptive_ratio_enabled', False))
            self.adaptiveRatioCard.setChecked(adaptive_on)
            self.adaptiveRatioRefHCard.setValue(int(getattr(self._config, 'aim_adaptive_ratio_ref_h', 80.0)))
            self.adaptiveRatioRefHCard.setEnabled(adaptive_on)
            posture_on = bool(getattr(self._config, 'aim_posture_aware_enabled', False))
            self.postureAwareCard.setChecked(posture_on)
            self.crouchAspectCard.setValue(int(round(getattr(self._config, 'aim_crouch_aspect_threshold', 1.2) * 100)))
            self.crouchAspectCard.setEnabled(posture_on)

            # Target class multi-select — class names are entirely
            # model-specific (config._detect_class_names, runtime-only,
            # populated on model load/hot-swap), so both the header card and
            # the checkbox list itself only show once the loaded model
            # actually reports >= 2 classes.
            has_classes = self.targetClassSelector.refresh(
                getattr(self._config, '_detect_class_names', None),
                getattr(self._config, 'aim_target_class_ids', []))
            self.targetClassCard.setVisible(has_classes)
            # targetClassSelector's own height changes (see its refresh()
            # docstring for why it can't reliably make this happen on its
            # own) — explicitly recompute targetAreaGroup's real height via
            # the same heightForWidth()-based call SettingCardGroup.
            # addSettingCard() already makes for every other card here,
            # rather than relying on ExpandLayout's fragile event-filter-only
            # auto-growth. Cheap and idempotent to call even when nothing
            # changed this tick.
            self.targetAreaGroup.adjustSize()
        finally:
            self._isLoadingConfig = False

    # ── Helpers ──────────────────────────────────

    @staticmethod
    def _sorted_com_ports(ports):
        def _num(p):
            m = re.search(r'(\d+)$', p.device)
            return int(m.group(1)) if m else 0
        return sorted(ports, key=_num, reverse=True)

    def _refreshComPorts(self):
        # Rebuild without emitting (that would write the first entry) and keep the selection.
        previous = self.comPortCombo.currentText()
        items = [t("no_com_port")]
        try:
            import serial.tools.list_ports
            items += [port.device for port in self._sorted_com_ports(serial.tools.list_ports.comports())]
        except ImportError:
            pass
        reset_items(self.comPortCombo, items, text=previous)

    def _updateMethodGroupVisibility(self, method):
        self._setGroupVisible(self.arduinoGroup, method == "arduino")
        self._setGroupVisible(self.xboxGroup, method == "xbox")
        self._setGroupVisible(self.vigemNetGroup, method == "vigem_network")

    # ── General Callbacks ────────────────────────

    def _onAimPartChanged(self, index):
        parts = ["head", "body", "custom"]
        if self._config and 0 <= index < len(parts):
            self._config.aim_part = parts[index]
        self._updateTargetAreaVisibility(parts[index] if 0 <= index < len(parts) else "head")

    def _updateTargetAreaVisibility(self, aim_part):
        is_head_or_body = aim_part in ("head", "body")
        uses_custom_y = aim_part == "custom"
        self.targetAreaGroup.titleLabel.setText(t("target_point_tracking", "Target Point Tracking"))
        # head_height_ratio and the adaptive-ratio scale it feeds are only
        # consumed by calculate_aim_target()'s Head/Body branches — Custom
        # mode uses aim_custom_y_pct instead, so these do nothing there.
        for card in [self.headHeightCard, self.adaptiveRatioCard, self.adaptiveRatioRefHCard]:
            card.setEnabled(is_head_or_body)
        # head_width_ratio/body_width_ratio are consumed only by auto_fire.py's
        # hit-zone geometry, entirely independent of aim_part — always tunable.
        self.headWidthCard.setEnabled(True)
        self.bodyWidthCard.setEnabled(True)
        # Posture-aware's crouch check overrides the aim_part switch inside
        # calculate_aim_target() and applies to every mode —
        # always tunable so it can't get silently stuck on/off from another tab.
        self.postureAwareCard.setEnabled(True)
        self.crouchAspectCard.setEnabled(True)
        self.customYCard.setEnabled(uses_custom_y)
        # Snap First is a Custom-only option; its two tuning cards also need the switch. Hidden, not greyed;
        # a hidden option keeps its saved value.
        self.customSnapCard.setVisible(uses_custom_y)
        _snap_on = uses_custom_y and self.customSnapCard.isChecked()
        self.customSnapGlideCard.setVisible(_snap_on)
        self.customSnapInsetCard.setVisible(_snap_on)
        head_h = self.headHeightCard.value() if hasattr(self.headHeightCard, 'value') else 20
        head_w = self.headWidthCard.value() if hasattr(self.headWidthCard, 'value') else 38
        body_w = self.bodyWidthCard.value() if hasattr(self.bodyWidthCard, 'value') else 87
        custom_y = self.customYCard.value() if hasattr(self.customYCard, 'value') else 30
        self.aimPreview.setParams(aim_part, head_h, head_w, body_w, custom_y)

    def _onMouseMoveChanged(self, text):
        # Only a user's change counts: while a config/preset is being loaded the combo is set
        # to the saved value, and the saved click method must not be overwritten by it.
        if self._config and not self._isLoadingConfig:
            self._config.mouse_move_method = text
            self._config.mouse_click_method = click_method_for_move(
                text, getattr(self._config, 'mouse_click_method', 'mouse_event'))
            if text == "ddxoft":
                try:
                    from win_utils import ensure_ddxoft_ready
                    ensure_ddxoft_ready()
                except ImportError:
                    pass
        self._updateMethodGroupVisibility(text)
        # Notify keys page to update MAKCU group visibility
        try:
            win = self.window()
            if hasattr(win, 'keysInterface'):
                win.keysInterface._updateMakcuVisibility()
        except Exception:
            pass

    # ── Arduino Callbacks ────────────────────────

    def _onComPortChanged(self, text):
        if self._config and text != t("no_com_port"):
            self._config.arduino_com_port = text

    def _onArduinoBaudChanged(self, text):
        if self._config and not self._isLoadingConfig:
            try:
                self._config.arduino_baud_rate = int(text)
            except ValueError:
                pass

    def _onArduinoConnectToggle(self):
        try:
            from win_utils import is_arduino_connected, disconnect_arduino
            if is_arduino_connected():
                disconnect_arduino()
                self._updateArduinoConnectionStatus()
            else:
                com_port = self.comPortCombo.currentText()
                if not com_port or com_port == t("no_com_port"):
                    notify(self, "warning", t("config_error"), t("no_com_port"))
                    return
                self._startArduinoConnect(com_port)
        except ImportError:
            notify(self, "warning", t("config_error"), "pyserial not installed.\npip install pyserial")

    def _startArduinoConnect(self, com_port: str) -> None:
        """Run connect_arduino() on a background thread instead of blocking
        the GUI thread for its 2s post-connect wait (Leonardo auto-restart)."""
        if self._arduinoConnectWorker is not None and self._arduinoConnectWorker.isRunning():
            return  # a connect attempt is already in flight
        self.arduinoConnectBtn.setEnabled(False)
        self.connectionLabel.setText(t("connecting", "Connecting..."))
        baud = int(getattr(self._config, 'arduino_baud_rate', 115200) or 115200) if self._config else 115200
        self._arduinoConnectWorker = _ArduinoConnectWorker(com_port, baud, parent=self)
        self._arduinoConnectWorker.finishedResult.connect(
            lambda ok, port=com_port: self._onArduinoConnectFinished(ok, port))
        self._arduinoConnectWorker.start()

    def _onArduinoConnectFinished(self, ok: bool, com_port: str) -> None:
        self.arduinoConnectBtn.setEnabled(True)
        if not ok:
            notify(self, "warning", t("config_error"),
                                f"Arduino {t('disconnected')}: {com_port}")
        self._updateArduinoConnectionStatus()

    def _updateArduinoConnectionStatus(self):
        try:
            from win_utils import is_arduino_connected
            if is_arduino_connected():
                self._isArduinoConnected = True
                self.connectionLabel.setText(t("connected"))
                self.connectionLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()}; font-weight: bold;")
                self.arduinoConnectBtn.setText(t("arduino_disconnect"))
            else:
                self._isArduinoConnected = False
                self.connectionLabel.setText(t("disconnected"))
                self.connectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
                self.arduinoConnectBtn.setText(t("arduino_connect"))
        except ImportError:
            self.connectionLabel.setText("pyserial N/A")
            self.connectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")

    def _onOpenGuide(self):
        from PyQt6.QtCore import QUrl
        guide_path = os.path.join(src_dir(), "Arduino_User_Guide.html")
        if os.path.exists(guide_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(guide_path))

    def _onSpoofDevice(self):
        reply = QMessageBox.question(
            self, t("spoof_confirm_title"),
            t("spoof_confirm_msg").replace("\\n", "\n"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            try:
                from win_utils.arduino_spoofer import spoof_arduino_board
                success, boards_path = spoof_arduino_board()
                if success:
                    notify(self, "success", t("spoof_success_title"),
                                            t("spoof_success_msg").replace("\\n", "\n"))
                else:
                    notify(self, "warning", t("spoof_error_title"),
                                        f"Spoof operation returned unsuccessful.\nFile: {boards_path}")
            except FileNotFoundError as e:
                notify(self, "warning", t("spoof_error_title"), str(e))
            except Exception as e:
                notify(self, "error", t("spoof_error_title"), f"Error: {e}")

    def _onVerifySpoof(self):
        try:
            from win_utils.arduino_spoofer import verify_spoof
            specific_port = None
            if self._config and self._config.arduino_com_port:
                specific_port = self._config.arduino_com_port
            is_spoofed, message = verify_spoof(specific_port)
            if is_spoofed:
                notify(self, "success", t("verify_success_title"), message)
            else:
                notify(self, "warning", t("verify_fail_title"), message)
        except Exception as e:
            notify(self, "error", t("verify_fail_title"), f"Error: {e}")

    def _onTestHeart(self):
        import math as _math
        import threading as _threading
        import time as _time
        reply = QMessageBox.question(
            self, t("test_heart_confirm_title"),
            t("test_heart_confirm_msg").replace("\\n", "\n"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            from win_utils.arduino_mouse import arduino_mouse
            if not arduino_mouse.is_connected():
                com_port = self._config.arduino_com_port if self._config else ""
                if not com_port:
                    notify(self, "warning", t("test_heart_confirm_title"),
                                        "Arduino not connected. Please set COM port first.")
                    return
                baud = int(getattr(self._config, 'arduino_baud_rate', 115200) or 115200)
                if not arduino_mouse.connect(com_port, baud):
                    notify(self, "warning", t("test_heart_confirm_title"),
                                        f"Failed to connect to {com_port}.")
                    return

            def _draw_heart():
                num_steps = 120
                scale = 3.0
                points = []
                for i in range(num_steps + 1):
                    angle = 2 * _math.pi * i / num_steps
                    x = 16 * (_math.sin(angle) ** 3)
                    y = -(13 * _math.cos(angle) - 5 * _math.cos(2 * angle)
                           - 2 * _math.cos(3 * angle) - _math.cos(4 * angle))
                    points.append((x * scale, y * scale))
                for i in range(1, len(points)):
                    dx = int(round(points[i][0] - points[i - 1][0]))
                    dy = int(round(points[i][1] - points[i - 1][1]))
                    if dx != 0 or dy != 0:
                        arduino_mouse.move(dx, dy)
                    _time.sleep(0.015)

            _threading.Thread(target=_draw_heart, daemon=True).start()

    # ── Xbox Callbacks ───────────────────────────

    def _onAimStartDelayChanged(self, value):
        if self._config:
            self._config.aim_start_delay_ms = int(value)

    def _onXboxSensitivityChanged(self, value):
        if self._config:
            self._config.xbox_sensitivity = value / 100.0
            try:
                from win_utils import set_xbox_sensitivity
                set_xbox_sensitivity(value / 100.0)
            except ImportError:
                pass

    def _onXboxDeadzoneChanged(self, value):
        if self._config:
            self._config.xbox_deadzone = value / 100.0
            try:
                from win_utils import set_xbox_deadzone
                set_xbox_deadzone(value / 100.0)
            except ImportError:
                pass

    def _applyXboxSettings(self):
        """Push the saved sensitivity / deadzone into the controller singleton.

        The sliders only reach it from their own change handlers, and loading blocks their signals, so
        a saved value, a loaded preset or a restart used to leave the controller on its defaults."""
        if not self._config:
            return
        try:
            from win_utils import set_xbox_sensitivity, set_xbox_deadzone
            set_xbox_sensitivity(float(getattr(self._config, 'xbox_sensitivity', 1.0)))
            set_xbox_deadzone(float(getattr(self._config, 'xbox_deadzone', 0.05)))
        except ImportError:
            pass

    def _onXboxConnectToggle(self):
        try:
            from win_utils import is_xbox_connected, connect_xbox, disconnect_xbox
            if is_xbox_connected():
                disconnect_xbox()
            else:
                self._applyXboxSettings()
                connect_xbox()
            self._updateXboxConnectionStatus()
        except ImportError:
            notify(self, "warning", t("config_error"),
                                 "vgamepad not installed.\npip install vgamepad\nInstall ViGEmBus driver.")

    def _updateXboxConnectionStatus(self):
        try:
            from win_utils import is_xbox_connected, is_xbox_available
            if not is_xbox_available():
                self.xboxConnectionLabel.setText("vgamepad " + t("disconnected"))
                self.xboxConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
                self.xboxConnectBtn.setText(t("xbox_connect"))
                return
            if is_xbox_connected():
                self._isXboxConnected = True
                self.xboxConnectionLabel.setText(t("connected"))
                self.xboxConnectionLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()}; font-weight: bold;")
                self.xboxConnectBtn.setText(t("xbox_disconnect"))
            else:
                self._isXboxConnected = False
                self.xboxConnectionLabel.setText(t("disconnected"))
                self.xboxConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
                self.xboxConnectBtn.setText(t("xbox_connect"))
        except ImportError:
            self.xboxConnectionLabel.setText("vgamepad N/A")
            self.xboxConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")

    # ── ViGEm Network Callbacks ────────────────────

    def _onVigemHostChanged(self):
        if self._config:
            self._config.vigem_net_host = self.vigemHostEdit.text().strip()

    def _onVigemPortChanged(self, value):
        if self._config:
            self._config.vigem_net_port = int(value)

    def _onVigemTokenChanged(self):
        if self._config:
            self._config.vigem_net_token = self.vigemTokenEdit.text()

    def _onVigemSensitivityChanged(self, value):
        if self._config:
            self._config.vigem_net_sensitivity = float(value)

    def _onVigemNumberChanged(self, attr, value):
        if self._config:
            setattr(self._config, attr, value)

    def _onVigemConnectToggle(self):
        try:
            from win_utils import is_vigem_network_connected, connect_vigem_network, disconnect_vigem_network
            if is_vigem_network_connected():
                disconnect_vigem_network()
            else:
                host = str(getattr(self._config, 'vigem_net_host', '') or '').strip()
                port = int(getattr(self._config, 'vigem_net_port', 5555))
                token = str(getattr(self._config, 'vigem_net_token', '') or '')
                if not host:
                    notify(self, "warning", "ViGEm Network", "Host is not configured.")
                    return
                connect_vigem_network(host, port, token, self._config)
            self._updateVigemConnectionStatus()
        except ImportError:
            pass

    def _updateVigemConnectionStatus(self):
        try:
            from win_utils import is_vigem_network_connected
            if is_vigem_network_connected():
                self.vigemConnectionLabel.setText("Connected")
                self.vigemConnectionLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()}; font-weight: bold;")
                self.vigemConnectBtn.setText("Disconnect")
            else:
                self.vigemConnectionLabel.setText("Disconnected")
                self.vigemConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
                self.vigemConnectBtn.setText("Connect")
        except ImportError:
            self.vigemConnectionLabel.setText("N/A")
            self.vigemConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")

    # === PID Callbacks ===

    def _onPidAxisChanged(self, routeKey: str):
        self.pidStackedWidget.setCurrentIndex(0 if routeKey == 'x' else 1)

    def _pidKpDivisor(self) -> float:
        """200.0 normally (slider 0-100 -> config 0.0-0.5), 100.0 with Unsafe
        Mode on (-> config 0.0-1.0). Both P sliders share one divisor."""
        unsafe = bool(self._config and getattr(self._config, 'pid_unsafe_mode', False))
        return 100.0 if unsafe else 200.0

    def _applyPidKpFormat(self, unsafe: bool):
        """Point both Kp sliders' labels at the divisor matching `unsafe`."""
        divisor = 100.0 if unsafe else 200.0
        self.pidPxCard.setFormatFunc(lambda v, _d=divisor: f"{v/_d:.2f}")
        self.pidPyCard.setFormatFunc(lambda v, _d=divisor: f"{v/_d:.2f}")

    def _onPidTimeNormChanged(self, checked: bool):
        if self._config and not self._isLoadingConfig:
            self._config.pid_time_normalize = bool(checked)

    def _onPidUnsafeChanged(self, checked: bool):
        checked = bool(checked)
        if self._config:
            self._config.pid_unsafe_mode = checked
        self._applyPidKpFormat(checked)
        if not checked:
            # Leaving Unsafe Mode: clamp any Kp that's currently above the
            # safe 0.50 cap back down so the slider (now capped at 0.50
            # again) and the stored config value can't silently disagree.
            if self._config:
                self._config.pid_kp_x = min(self._config.pid_kp_x, 0.5)
                self._config.pid_kp_y = min(self._config.pid_kp_y, 0.5)
        kp_divisor = self._pidKpDivisor()
        if self._config:
            self.pidPxCard.setValue(min(100, int(round(self._config.pid_kp_x * kp_divisor))))
            self.pidPyCard.setValue(min(100, int(round(self._config.pid_kp_y * kp_divisor))))

    def _onPidChanged(self, attr, value, is_bool=False):
        if self._config:
            if is_bool:
                setattr(self._config, attr, value)
            else:
                # Kp sliders are scaled so full travel (0–100) spans config 0.0–0.5
                # normally, or 0.0-1.0 with Unsafe Mode on — see _pidKpDivisor().
                # Ki/Kd always use /100.
                divisor = self._pidKpDivisor() if attr in ('pid_kp_x', 'pid_kp_y') else 100.0
                setattr(self._config, attr, value / divisor)

    # === Humanization Callbacks ===

    def _loadHumanizationFromConfig(self):
        """Push self._config.humanization into every Humanization widget. Shared by
        _loadFromConfig() and the Reset to Defaults button so both stay in
        sync with one code path."""
        if not self._config:
            return
        hcfg = getattr(self._config, 'humanization', None)
        h_on = bool(getattr(hcfg, 'enabled', False))
        self.humanizationEnableCard.setChecked(h_on)
        self.humanizationIntensityCard.setValue(int(round(getattr(hcfg, 'intensity', 0.5) * 100)))
        self.humanizationMicroJitterCard.setChecked(bool(getattr(hcfg, 'micro_jitter_enabled', True)))
        self.humanizationJitterBaseCard.setValue(
            min(200, max(0, int(round(getattr(hcfg, 'micro_jitter_base', 0.20) * 100)))))
        self.humanizationJitterScaleCard.setValue(
            min(200, max(0, int(round(getattr(hcfg, 'micro_jitter_scale', 0.025) * 1000)))))
        self.humanizationMicroJitterIdleCard.setChecked(bool(getattr(hcfg, 'micro_jitter_idle_enabled', False)))
        self.humanizationMotionVariationCard.setChecked(bool(getattr(hcfg, 'motion_variation_enabled', True)))
        self.humanizationMotionVariationRangeCard.setValue(
            min(200, max(0, int(round(getattr(hcfg, 'motion_variation_range', 0.06) * 1000)))))
        self.humanizationSpeedShapingCard.setChecked(bool(getattr(hcfg, 'speed_shaping_enabled', True)))
        self.humanizationSpeedShapingLowCard.setValue(
            min(100, max(0, int(round(getattr(hcfg, 'speed_shaping_low', 4.0) * 5)))))
        self.humanizationSpeedShapingHighCard.setValue(
            min(100, max(0, int(round(getattr(hcfg, 'speed_shaping_high', 22.0) * 2)))))
        self.humanizationSpeedShapingLowFactorCard.setValue(
            min(100, max(0, int(round(getattr(hcfg, 'speed_shaping_low_factor', 0.88) * 100)))))
        self._updateHumanizationSubEnabled()

    def _updateHumanizationSubEnabled(self):
        """Enable the Humanization cards only while the master switch is on; a feature's fine-tuning
        cards also need that feature's own toggle. Hidden rather than greyed out, like the other
        conditional options."""
        h_on = self.humanizationEnableCard.isChecked()
        for card in (self.humanizationIntensityCard, self.humanizationMicroJitterCard,
                     self.humanizationMotionVariationCard, self.humanizationSpeedShapingCard):
            card.setEnabled(h_on)
        # Each fine-tuning card shows only while the master switch and its own feature toggle are on.
        jitter_on = h_on and self.humanizationMicroJitterCard.isChecked()
        for card in (self.humanizationJitterBaseCard, self.humanizationJitterScaleCard,
                     self.humanizationMicroJitterIdleCard):
            card.setEnabled(jitter_on)
            card.setVisible(jitter_on)
        variation_on = h_on and self.humanizationMotionVariationCard.isChecked()
        self.humanizationMotionVariationRangeCard.setEnabled(variation_on)
        self.humanizationMotionVariationRangeCard.setVisible(variation_on)
        shaping_on = h_on and self.humanizationSpeedShapingCard.isChecked()
        for card in (self.humanizationSpeedShapingLowCard, self.humanizationSpeedShapingHighCard,
                     self.humanizationSpeedShapingLowFactorCard):
            card.setEnabled(shaping_on)
            card.setVisible(shaping_on)

    def _onHumanizationEnableChanged(self, checked):
        h_on = bool(checked)
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.enabled = h_on
        self._updateHumanizationSubEnabled()

    def _onHumanizationIntensityChanged(self, value):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.intensity = value / 100.0

    def _onHumanizationMicroJitterChanged(self, checked):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.micro_jitter_enabled = bool(checked)
        self._updateHumanizationSubEnabled()

    def _onHumanizationMotionVariationChanged(self, checked):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.motion_variation_enabled = bool(checked)
        self._updateHumanizationSubEnabled()

    def _onHumanizationSpeedShapingChanged(self, checked):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.speed_shaping_enabled = bool(checked)
        self._updateHumanizationSubEnabled()

    def _onHumanizationJitterBaseChanged(self, value):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.micro_jitter_base = value / 100.0

    def _onHumanizationJitterScaleChanged(self, value):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.micro_jitter_scale = value / 1000.0

    def _onHumanizationMotionVariationRangeChanged(self, value):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.motion_variation_range = value / 1000.0

    def _onHumanizationSpeedShapingLowChanged(self, value):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.speed_shaping_low = value / 5.0

    def _onHumanizationSpeedShapingHighChanged(self, value):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.speed_shaping_high = value / 2.0

    def _onHumanizationSpeedShapingLowFactorChanged(self, value):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.speed_shaping_low_factor = value / 100.0

    def _onHumanizationMicroJitterIdleChanged(self, checked):
        if self._config and getattr(self._config, 'humanization', None) is not None:
            self._config.humanization.micro_jitter_idle_enabled = bool(checked)

    def _onHumanizationResetClicked(self):
        """Reset the entire Humanization block (master toggle, Intensity,
        every feature toggle and every fine-tuning value) back to the HumanizationConfig dataclass
        defaults, then refresh the widgets."""
        if not self._config:
            return
        from core.humanization import HumanizationConfig
        self._config.humanization = HumanizationConfig()
        self._loadHumanizationFromConfig()

    # === Target Priority Callbacks ===

    def _onTargetPriorityModeChanged(self, text):
        if self._config:
            self._config.target_priority_mode = str(text).lower()
        self._updateAimTuningVisibility()

    def _onProximityEnableChanged(self, checked):
        self._setCfgValue('proximity_enabled', bool(checked))
        self._updateAimTuningVisibility()

    def _onTargetPriorityWeightChanged(self, value):
        if self._config:
            self._config.target_priority_confidence_weight = value / 100.0

    # === Target Tracking Callbacks ===

    def _loadRecoilFromConfig(self):
        c = self._config
        self.recoilEnableCard.setChecked(bool(getattr(c, 'recoil_enabled', False)))
        self.recoilStrengthCard.setValue(int(getattr(c, 'recoil_strength', 100)))
        self.recoilScaleCard.setValue(int(round(float(getattr(c, 'recoil_scale', 1.0)) * 10)))
        self.recoilNoTargetCard.setChecked(bool(getattr(c, 'recoil_without_target', False)))
        self.recoilOnTargetCard.setChecked(bool(getattr(c, 'recoil_on_target', True)))
        self._refreshRecoilContext()
        self._updateAimTuningVisibility()

    def _refreshRecoilContext(self):
        from core.recoil_pattern import describe_context
        self.recoilContextLabel.setText(describe_context(getattr(self._config, 'recoil_context', None)) or "—")

    def _onRecoilChanged(self, *_args):
        if not self._config or self._isLoadingConfig:
            return
        c = self._config
        c.recoil_enabled = bool(self.recoilEnableCard.isChecked())
        c.recoil_strength = int(self.recoilStrengthCard.value())
        c.recoil_scale = max(0.1, min(100.0, self.recoilScaleCard.value() / 10.0))
        c.recoil_without_target = bool(self.recoilNoTargetCard.isChecked())
        c.recoil_on_target = bool(self.recoilOnTargetCard.isChecked())
        self._updateAimTuningVisibility()

    def _onAimMathChanged(self, *_args):
        # Reads all 14 Advanced Aim Tuning widgets; while _loadFromConfig()
        # is still setting them it would write the not-yet-updated ones'
        # old values back over a preset/web change.
        if not self._config or self._isLoadingConfig:
            return
        self._config.prediction_adaptive_lead = bool(self.predictionAdaptiveLeadCard.isChecked())
        self._config.prediction_capture_timestamps = bool(self.captureTimestampsCard.isChecked())
        self._config.prediction_lsq_fit = bool(self.lsqFitCard.isChecked())
        self._config.prediction_accel_comp = int(self.predictionAccelCard.value())
        self._config.prediction_velocity_deadzone_px_s = float(self.velocityDeadzoneCard.value())
        self._config.aim_ema_smoothing_enabled = bool(self.emaSmoothingCard.isChecked())
        self._config.aim_ema_smoothing = self.emaAmountCard.value() / 100.0
        self._config.aim_x_offset_frac = self.aimXOffsetCard.value() / 100.0
        self._config.aim_y_offset_frac = self.aimYOffsetCard.value() / 100.0
        self._updateAimTuningVisibility()

    def _updateAimTuningVisibility(self):
        """Show each Advanced Aim Tuning sub-setting only while the option it
        tunes is active — hidden rather than greyed out, same as Humanization."""
        pred_on = self.predictionEnableCard.isChecked()
        # The Anchor Estimator group below is tuning for Box Prediction (Inference page), not the Aim Lead.
        self.predictionAdaptiveLeadCard.setVisible(pred_on)
        self.captureTimestampsCard.setVisible(pred_on)
        self.lsqFitCard.setVisible(pred_on)
        self.predictionAccelCard.setVisible(pred_on)
        r_on = self.recoilEnableCard.isChecked()
        self.recoilStrengthCard.setVisible(r_on)
        self.recoilScaleCard.setVisible(r_on)
        self.recoilNoTargetCard.setVisible(r_on)
        self.recoilOnTargetCard.setVisible(r_on)
        self.recoilContextCard.setVisible(r_on)
        self.velocityDeadzoneCard.setVisible(pred_on)
        self.emaAmountCard.setVisible(self.emaSmoothingCard.isChecked())

        # The rest of the "only while its parent option is on" rules (hidden, values kept; nothing here
        # writes config): prediction timing, sticky-lock tuning, Kalman noise, camera compensation size,
        # the Y-recoil detail cards and the composite-only confidence weight.
        self.predictionHorizonCard.setVisible(pred_on)
        self.predictionMaxVelCard.setVisible(pred_on)
        self.predictionHistoryCard.setVisible(pred_on)
        sticky_on = self.stickyLockCard.isChecked()
        self.lockDecayCard.setVisible(sticky_on)
        for _attr, *_rest in _LOCK_CARDS:
            getattr(self, _attr).setVisible(sticky_on)
        kalman_on = self.kalmanEnableCard.isChecked()
        self.kalmanProcessNoiseCard.setVisible(kalman_on)
        self.kalmanMeasNoiseCard.setVisible(kalman_on)
        y_on = self.pidYReduceEnableCard.isChecked()
        for card in (self.pidYReduceDelayCard, self.pidYReduceFloorCard, self.pidYReduceRampCard,
                     self.pidYReduceSettleCard, self.pidYReduceVelCard):
            card.setVisible(y_on)
        self.targetPriorityWeightCard.setVisible(self.targetPriorityModeCombo.currentText() == "Composite")
        prox_on = self.proximityEnableCard.isChecked()          # hidden, never greyed out
        for _a in ("proximityStrengthCard", "proximityCompeteCard", "proximityDwellCard"):
            getattr(self, _a).setVisible(prox_on)
        self._updateAnchorEstimatorVisibility()

    def _updateAnchorEstimatorVisibility(self):
        """The estimator tuning shows while Box Prediction (Inference page, read from config) uses it.
        Hidden, never greyed; values are kept."""
        shared = bool(getattr(self._config, 'anchor_enabled', False)) if self._config else False
        self._setGroupVisible(self.anchorEstGroup, shared)
        idx = self.anchorModeCombo.currentIndex()
        mode = _ANCHOR_MODES[idx] if 0 <= idx < len(_ANCHOR_MODES) else 'adaptive'
        for card in (self.anchorModeCard, self.anchorStrengthCard, self.anchorAccelCard, self.anchorConfCard,
                     self.anchorHistoryCard, self.anchorMaxDistCard):
            card.setVisible(shared)
        self.anchorSmoothingCard.setVisible(shared and mode in ('smoothed', 'adaptive'))

    def _setCfgValue(self, name, value):
        if self._config and not self._isLoadingConfig:
            setattr(self._config, name, value)

    def _onAnchorModeChanged(self, index):
        if self._config and not self._isLoadingConfig and 0 <= index < len(_ANCHOR_MODES):
            self._config.anchor_mode = _ANCHOR_MODES[index]
        self._updateAimTuningVisibility()

    def _onPredictionEnableChanged(self, checked):
        if self._config:
            self._config.prediction_enabled = bool(checked)
        self._updateAimTuningVisibility()

    def _onPredictionHorizonChanged(self, value):
        if self._config:
            self._config.prediction_horizon_ms = float(value)

    def _onPredictionMaxVelChanged(self, value):
        if self._config:
            self._config.prediction_max_velocity = float(value)

    def _onPredictionHistoryChanged(self, value):
        if self._config:
            self._config.prediction_history_len = int(value)

    def _onStickyLockChanged(self, checked):
        if self._config:
            self._config.sticky_lock_enabled = bool(checked)
        self._updateAimTuningVisibility()

    def _onLockDecayChanged(self, value):
        if self._config:
            self._config.lock_persistence_ms = int(value)

    def _onKalmanEnableChanged(self, checked):
        if self._config:
            self._config.kalman_enabled = bool(checked)
        self._updateAimTuningVisibility()

    def _onKalmanProcessNoiseChanged(self, value):
        if self._config:
            self._config.kalman_process_noise = value / 100.0

    def _onKalmanMeasNoiseChanged(self, value):
        if self._config:
            self._config.kalman_measurement_noise = value / 100.0

    def _onCamMotionCompChanged(self, checked):
        if self._config:
            self._config.cam_motion_comp_enabled = bool(checked)
        self._updateAimTuningVisibility()

    def _onHeadWidthChanged(self, value):
        if self._config:
            self._config.head_width_ratio = value / 100.0
        self._refreshPreview()

    def _onHeadHeightChanged(self, value):
        if self._config:
            self._config.head_height_ratio = value / 100.0
        self._refreshPreview()

    def _onBodyWidthChanged(self, value):
        if self._config:
            self._config.body_width_ratio = value / 100.0
        self._refreshPreview()

    def _onCustomSnapChanged(self, checked):
        if self._config:
            self._config.aim_custom_snap_enabled = bool(checked)
        self._updateTargetAreaVisibility(self._config.aim_part if self._config else "custom")

    def _onCustomSnapGlideChanged(self, value):
        if self._config:
            self._config.aim_custom_snap_glide_ms = int(value)

    def _onCustomSnapInsetChanged(self, value):
        if self._config:
            self._config.aim_custom_snap_inset_px = int(value)

    def _onCustomYChanged(self, value):
        if self._config:
            self._config.aim_custom_y_pct = float(value)
        self._refreshPreview()

    def _refreshPreview(self):
        parts = ["head", "body", "custom"]
        idx = self.aimPartCombo.currentIndex()
        aim_part = parts[idx] if 0 <= idx < len(parts) else "custom"
        self.aimPreview.setParams(
            aim_part,
            self.headHeightCard.value() if hasattr(self.headHeightCard, 'value') else 20,
            self.headWidthCard.value()  if hasattr(self.headWidthCard,  'value') else 38,
            self.bodyWidthCard.value()  if hasattr(self.bodyWidthCard,  'value') else 87,
            self.customYCard.value()    if hasattr(self.customYCard,    'value') else 30,
        )

    def _onAdaptiveRatioChanged(self, checked):
        if self._config:
            self._config.aim_adaptive_ratio_enabled = bool(checked)
        self.adaptiveRatioRefHCard.setEnabled(bool(checked))

    def _onAdaptiveRatioRefHChanged(self, value):
        if self._config:
            self._config.aim_adaptive_ratio_ref_h = float(value)

    def _onPostureAwareChanged(self, checked):
        if self._config:
            self._config.aim_posture_aware_enabled = bool(checked)
        self.crouchAspectCard.setEnabled(bool(checked))

    def _onCrouchAspectChanged(self, value):
        if self._config:
            self._config.aim_crouch_aspect_threshold = value / 100.0

    def _onTargetClassSelectionChanged(self, ids):
        if self._config:
            self._config.aim_target_class_ids = list(ids)

    def retranslateUi(self):
        """Refresh translations"""
        super().retranslateUi()

        self.generalGroup.titleLabel.setText(t("general_params"))
        self.vigemInputDzCard.titleLabel.setText(t("vigem_input_deadzone", "Input Dead Zone"))
        self.vigemInputDzCard.contentLabel.setText(t("vigem_input_deadzone_desc", "Stick values below this fraction of full travel are ignored (jitter filter)"))
        self.vigemGameDzCard.titleLabel.setText(t("vigem_game_deadzone", "Game Dead Zone"))
        self.vigemGameDzCard.contentLabel.setText(t("vigem_game_deadzone_desc", "The game's own inner stick dead zone; small corrections are pushed past it so they still register (0 = off)"))
        self.vigemReleaseCard.titleLabel.setText(t("vigem_release_ms", "Stick Release Time"))
        self.vigemReleaseCard.contentLabel.setText(t("vigem_release_ms_desc", "Recenter the stick this long after the last aim move, so it never keeps drifting"))
        self.aimPartCard.titleLabel.setText(t("aim_part"))
        self.mouseMoveCard.titleLabel.setText(t("mouse_move_method"))
        self.aimStartDelayCard.titleLabel.setText(t("aim_start_delay", "Aim Delay"))
        self.aimStartDelayCard.contentLabel.setText(t("aim_start_delay_desc", "Wait this long after aiming engages before the mouse starts moving (0 = instant)"))

        self.comPortCard.titleLabel.setText(t("arduino_com_port"))
        self.comRefreshBtn.setText(t("refresh"))
        self.arduinoBaudCard.titleLabel.setText(t("arduino_baud_rate", "Baud Rate"))
        self.arduinoBaudCard.contentLabel.setText(t("arduino_baud_rate_desc", "⚠ Must match the baud rate in your Arduino sketch"))
        self.connectionCard.titleLabel.setText(t("connected") + " / " + t("disconnected"))
        self.arduinoConnectCard.titleLabel.setText(t("arduino_connect"))
        self.arduinoConnectCard.contentLabel.setText(t("arduino_connect_desc"))
        self._updateArduinoConnectionStatus()
        self.guideCard.titleLabel.setText(t("arduino_guide"))
        self.guideBtn.setText(t("arduino_guide"))
        self.spoofCard.titleLabel.setText(t("spoof_device"))
        self.spoofBtn.setText(t("spoof_device"))
        self.verifySpoofCard.titleLabel.setText(t("verify_spoof"))
        self.verifySpoofBtn.setText(t("verify_spoof"))
        self.testHeartCard.titleLabel.setText(t("test_move_heart"))
        self.testHeartBtn.setText(t("test_move_heart"))

        self.xboxSensitivityCard.titleLabel.setText(t("xbox_sensitivity"))
        self.xboxDeadzoneCard.titleLabel.setText(t("xbox_deadzone"))
        self.xboxConnectionCard.titleLabel.setText(t("connected") + " / " + t("disconnected"))
        self.xboxConnectCard.titleLabel.setText(t("xbox_connect"))
        self.xboxConnectCard.contentLabel.setText(t("xbox_connect_desc"))
        self._updateXboxConnectionStatus()

        self.pidGroup.titleLabel.setText(t("aim_speed_pid"))
        self.pidTimeNormCard.titleLabel.setText(t("pid_time_normalize", "Frame-Rate Independent PID"))
        self.pidTimeNormCard.contentLabel.setText(t("pid_time_normalize_desc", "Scale the P and I response by elapsed time so aim speed stays the same when the inference FPS changes. Off keeps the original per-frame feel; identical at 60 FPS."))
        self.pidUnsafeCard.titleLabel.setText(t("pid_unsafe_mode", "Unsafe Mode"))
        self.pidUnsafeCard.contentLabel.setText(t("pid_unsafe_mode_desc", "Let the P (reaction speed) sliders be dragged past the proven-stable 0.50 cap, up to 1.00. Higher values can cause oscillation/overshoot — tune carefully."))
        self.pidAxisPivot.setItemText('x', t("horizontal_x"))
        self.pidAxisPivot.setItemText('y', t("vertical_y"))
        self.pidPxCard.titleLabel.setText(t("reaction_speed_p"))
        self.pidIxCard.titleLabel.setText(t("error_correction_i"))
        self.pidDxCard.titleLabel.setText(t("stability_suppression_d"))
        self.pidPyCard.titleLabel.setText(t("reaction_speed_p"))
        self.pidIyCard.titleLabel.setText(t("error_correction_i"))
        self.pidDyCard.titleLabel.setText(t("stability_suppression_d"))
        self.maxMovePerFrameCard.titleLabel.setText("Max Move Per Frame")
        self.yReduceGroup.titleLabel.setText("Y-Axis Recoil Suppression")
        self.pidYReduceEnableCard.titleLabel.setText(t("aim_y_reduce_enable"))
        self.pidYReduceDelayCard.titleLabel.setText(t("aim_y_reduce_delay"))
        self.pidYReduceFloorCard.titleLabel.setText("Y Floor")
        self.pidYReduceRampCard.titleLabel.setText("Y Ramp Window")
        self.pidYReduceSettleCard.titleLabel.setText("Y Settle Threshold")
        self.pidYReduceVelCard.titleLabel.setText("Y Velocity Restore")

        self.humanizationGroup.titleLabel.setText(t("humanization", "Humanization"))
        self.humanizationEnableCard.titleLabel.setText(t("humanization_enabled", "Enable Humanization"))
        self.humanizationEnableCard.contentLabel.setText(t("humanization_desc", "Perturb the final mouse output to look less robotic. Operates only on dx/dy — never touches detection or PID state."))
        self.humanizationIntensityCard.titleLabel.setText(t("humanization_intensity", "Intensity"))
        self.humanizationIntensityCard.contentLabel.setText(t("humanization_intensity_desc", "0% = robotic precision, 100% = fully human-like. Scales every effect below."))
        self.humanizationMicroJitterCard.titleLabel.setText(t("humanization_micro_jitter", "Micro-Jitter"))
        self.humanizationMicroJitterCard.contentLabel.setText(t("humanization_micro_jitter_desc", "Small zero-mean noise added to every move, scaled by movement size."))
        self.humanizationJitterBaseCard.titleLabel.setText(t("humanization_jitter_base", "Jitter Base"))
        self.humanizationJitterBaseCard.contentLabel.setText(t("humanization_jitter_base_desc", "Minimum jitter amplitude added every frame, in pixels."))
        self.humanizationJitterScaleCard.titleLabel.setText(t("humanization_jitter_scale", "Jitter Scale"))
        self.humanizationJitterScaleCard.contentLabel.setText(t("humanization_jitter_scale_desc", "Extra jitter added per pixel of movement, as % of movement size."))
        self.humanizationMicroJitterIdleCard.titleLabel.setText(t("humanization_micro_jitter_idle", "Apply While Aiming Idle"))
        self.humanizationMicroJitterIdleCard.contentLabel.setText(t("humanization_micro_jitter_idle_desc", "Also apply Micro-Jitter's tremor while the aim key is held but no target is locked, instead of holding perfectly still."))
        self.humanizationMotionVariationCard.titleLabel.setText(t("humanization_motion_variation", "Motion Variation"))
        self.humanizationMotionVariationCard.contentLabel.setText(t("humanization_motion_variation_desc", "Randomize output scale slightly each frame (mean-preserving, no drift)."))
        self.humanizationMotionVariationRangeCard.titleLabel.setText(t("humanization_motion_variation_range", "Variation Range"))
        self.humanizationMotionVariationRangeCard.contentLabel.setText(t("humanization_motion_variation_range_desc", "Random output-scale range applied each frame (mean-preserving)."))
        self.humanizationSpeedShapingCard.titleLabel.setText(t("humanization_speed_shaping", "Speed Shaping"))
        self.humanizationSpeedShapingCard.contentLabel.setText(t("humanization_speed_shaping_desc", "Compress small corrections and pass through large movements unmodified, like human fine-motor control."))
        self.humanizationSpeedShapingLowCard.titleLabel.setText(t("humanization_speed_shaping_low", "Fine-Control Threshold"))
        self.humanizationSpeedShapingLowCard.contentLabel.setText(t("humanization_speed_shaping_low_desc", "Movements below this size are compressed by the Low-Speed Factor."))
        self.humanizationSpeedShapingHighCard.titleLabel.setText(t("humanization_speed_shaping_high", "Full-Speed Threshold"))
        self.humanizationSpeedShapingHighCard.contentLabel.setText(t("humanization_speed_shaping_high_desc", "Movements above this size pass through unmodified."))
        self.humanizationSpeedShapingLowFactorCard.titleLabel.setText(t("humanization_speed_shaping_low_factor", "Low-Speed Factor"))
        self.humanizationSpeedShapingLowFactorCard.contentLabel.setText(t("humanization_speed_shaping_low_factor_desc", "Magnitude scale applied to movements below the Fine-Control Threshold."))
        self.humanizationResetCard.titleLabel.setText(t("humanization_reset", "Reset to Defaults"))
        self.humanizationResetCard.contentLabel.setText(t("humanization_reset_desc", "Reset the whole Humanization section — Intensity, every feature toggle and every fine-tuning value — back to default values."))
        self.humanizationResetBtn.setText(t("humanization_reset", "Reset to Defaults"))

        self.targetPriorityGroup.titleLabel.setText(t("target_priority", "Target Priority"))
        self.recoilGroup.titleLabel.setText(t("recoil_group", "Recoil Pattern"))
        for _a, (_k, _title, _desc) in _RECOIL_TEXT.items():
            _c = getattr(self, _a)
            _c.titleLabel.setText(t(_k, _title))
            _c.contentLabel.setText(t(_k + "_desc", _desc))
        self.predictionAccelCard.titleLabel.setText(t("prediction_accel", "Lead Acceleration"))
        self.predictionAccelCard.contentLabel.setText(t("prediction_accel_desc", "Also lead by how fast the target's speed is changing (strafe starts/reversals). Noise-gated: only counts when the motion clearly accelerates. Uses at least 6 history points."))
        self.targetPriorityModeCard.titleLabel.setText(t("target_priority_mode", "Priority Mode"))
        self.targetPriorityModeCard.contentLabel.setText(t("target_priority_mode_desc", "How to select the best target"))
        self.targetPriorityWeightCard.titleLabel.setText(t("target_priority_confidence_weight", "Confidence Weight"))
        self.targetPriorityWeightCard.contentLabel.setText(t("target_priority_weight_desc", "Used in Composite mode only"))
        for _a, (_k, _title, _desc) in _PROXIMITY_TEXT.items():
            _c = getattr(self, _a)
            _c.titleLabel.setText(t(_k, _title))
            _c.contentLabel.setText(t(_k + "_desc", _desc))

        self.trackingGroup.titleLabel.setText(t("target_tracking", "Target Tracking"))
        self.mathGroup.titleLabel.setText(t("aim_tuning_group", "Advanced Aim Tuning"))
        for attr, title_key, title, desc_key, desc in _TUNING_TEXT:
            card = getattr(self, attr)
            card.titleLabel.setText(t(title_key, title))
            if desc_key:
                card.contentLabel.setText(t(desc_key, desc))
        self.targetAreaGroup.titleLabel.setText(t("target_point_tracking", "Target Point Tracking"))
        for attr, key, title, desc, *_rest in _LOCK_CARDS:
            card = getattr(self, attr)
            card.titleLabel.setText(t(key, title))
            card.contentLabel.setText(t(key + "_desc", desc))
        self.anchorEstGroup.titleLabel.setText(t("anchor_estimator", "Anchor Estimator"))
        for attr, key, title, desc in _ANCHOR_EST_TEXT:
            card = getattr(self, attr)
            card.titleLabel.setText(t(key, title))
            card.contentLabel.setText(t(key + "_desc", desc))
        for i, (key, default) in enumerate((("anchor_mode_velocity", "Velocity"),
                                            ("anchor_mode_smoothed", "Smoothed"), ("anchor_mode_adaptive", "Adaptive"))):
            self.anchorModeCombo.setItemText(i, t(key, default))
        self.predictionEnableCard.titleLabel.setText(t("prediction_enabled", "Aim Lead"))
        self.predictionEnableCard.contentLabel.setText(t("prediction_desc", "Aim slightly ahead of a moving target: extrapolates its position forward by the Aim Lead Horizon."))
        self.predictionHorizonCard.titleLabel.setText(t("prediction_horizon", "Aim Lead Horizon"))
        self.predictionMaxVelCard.titleLabel.setText(t("prediction_max_velocity", "Max Velocity Cap"))
        self.predictionMaxVelCard.contentLabel.setText(t("prediction_max_vel_desc", "Speeds above this only count as a detection jump when the motion is also inconsistent; steady fast motion keeps its lead"))
        self.predictionHistoryCard.titleLabel.setText(t("prediction_history", "Aim Lead History"))
        self.predictionHistoryCard.contentLabel.setText(t("prediction_history_desc", "How many recent detections the Aim Lead velocity estimate uses."))
        self.stickyLockCard.titleLabel.setText(t("sticky_lock_enabled", "Sticky Target Lock"))
        self.stickyLockCard.contentLabel.setText(t("sticky_lock_desc", "Lock onto a target and hold aim across short detection gaps."))
        self.lockDecayCard.titleLabel.setText(t("lock_persistence", "Lock Persistence"))
        self.lockDecayCard.contentLabel.setText(t("lock_persistence_desc", "How long aim is held after the target is lost before the lock is released (time-based, so it behaves the same at any inference FPS). Never longer than Lost Target Timeout."))
        self.kalmanEnableCard.titleLabel.setText(t("kalman_enabled_label", "Kalman Filter"))
        self.kalmanEnableCard.contentLabel.setText(t("kalman_enabled_desc", "2D Kalman filter for aim-point smoothing."))
        self.kalmanProcessNoiseCard.titleLabel.setText(t("kalman_process_noise_label", "Process Noise"))
        self.kalmanProcessNoiseCard.contentLabel.setText(t("kalman_noise_desc", "Lower = smoother but slower to react"))
        self.kalmanMeasNoiseCard.titleLabel.setText(t("kalman_meas_noise_label", "Measurement Noise"))
        self.kalmanMeasNoiseCard.contentLabel.setText(t("kalman_meas_noise_desc", _KALMAN_MEAS_NOISE_DESC))
        self.camMotionCompCard.titleLabel.setText(t("cam_motion_comp_enabled", "Camera Motion Compensation"))
        self.camMotionCompCard.contentLabel.setText(t("cam_motion_comp_desc", "Subtract per-frame global scene shift (phase correlation) from aim error to cancel camera shake."))

        parts = ["head", "body", "custom"]
        idx = self.aimPartCombo.currentIndex()
        self._updateTargetAreaVisibility(parts[idx] if 0 <= idx < len(parts) else "head")
        self.customYCard.titleLabel.setText(t("aim_custom_y_pct", "Custom Aim Y Position"))
        self.viewSegment.setItemText('aim', t("aim_view_aim", "Aim"))
        self.viewSegment.setItemText('experimental', t("aim_view_experimental", "Experimental"))
        self.experimentalGroup.titleLabel.setText(t("aim_experimental_group", "Experimental"))
        self.experimentalNoteCard.titleLabel.setText(t("aim_experimental_note", "Experimental features"))
        self.experimentalNoteCard.contentLabel.setText(t("aim_experimental_desc", "Off by default. They may change or be removed in a later version, and their feel is not yet verified in game."))
        self.arcCard.titleLabel.setText(t("aim_arc", "Lateral Arc"))
        self.arcCard.contentLabel.setText(t("aim_arc_desc", "Bow the approach to a target: each aim step is turned by a small angle that is zero at the start and at the target and largest in between."))
        self.arcAngleCard.titleLabel.setText(t("aim_arc_angle", "Arc Angle"))
        self.arcAngleCard.contentLabel.setText(t("aim_arc_angle_desc", "Largest turn of an aim step, reached halfway to the target. Larger = a wider bow and a slightly longer path."))
        self.arcSideCard.titleLabel.setText(t("aim_arc_side", "Arc Side"))
        self.arcSideCard.contentLabel.setText(t("aim_arc_side_desc", "Which side of the line to the target the path bows to. Random picks a side for each new lock; Alternate flips it each lock."))
        self.arcMinDistCard.titleLabel.setText(t("aim_arc_min_distance", "Minimum Distance"))
        self.arcMinDistCard.contentLabel.setText(t("aim_arc_min_distance_desc", "A lock that starts closer than this to the target gets no arc."))
        self.customSnapCard.titleLabel.setText(t("aim_custom_snap", "Snap to Nearest Part First"))
        self.customSnapCard.contentLabel.setText(t("aim_custom_snap_desc", "Custom only: aim at the closest part of the box first, then glide to the Custom point once the crosshair is inside it."))
        self.customSnapGlideCard.titleLabel.setText(t("aim_custom_snap_glide", "Snap Glide Time"))
        self.customSnapGlideCard.contentLabel.setText(t("aim_custom_snap_glide_desc", "How long the aim point takes to move from the nearest part to the Custom point (0 = instantly)."))
        self.customSnapInsetCard.titleLabel.setText(t("aim_custom_snap_inset", "Snap Inside Margin"))
        self.customSnapInsetCard.contentLabel.setText(t("aim_custom_snap_inset_desc", "How far inside the box edge the crosshair must be before the glide starts."))
        self.customYCard.contentLabel.setText(t("aim_custom_y_desc", "0% = top of box, 100% = bottom. ~20% = head, ~60% = body."))
        self.headWidthCard.titleLabel.setText(t("head_width_ratio"))
        self.headHeightCard.titleLabel.setText(t("head_height_ratio"))
        self.headHeightCard.contentLabel.setText(t("body_height_note"))
        self.bodyWidthCard.titleLabel.setText(t("body_width_ratio"))
        self.adaptiveRatioCard.titleLabel.setText(t("aim_adaptive_ratio_enabled", "Distance-Adaptive Ratio"))
        self.adaptiveRatioCard.contentLabel.setText(t("aim_adaptive_ratio_desc", "Scale head ratio inversely with box size — keeps head aim accurate from close to long range."))
        self.adaptiveRatioRefHCard.titleLabel.setText(t("aim_adaptive_ratio_ref_h", "Reference Box Height"))
        self.adaptiveRatioRefHCard.contentLabel.setText(t("aim_adaptive_ratio_ref_h_desc", "Box height (px) where head ratio is nominal. Match to your typical close-range target."))
        self.postureAwareCard.titleLabel.setText(t("aim_posture_aware_enabled", "Posture-Aware Targeting"))
        self.postureAwareCard.contentLabel.setText(t("aim_posture_aware_desc", "Fall back to centre-mass when box is wider than tall (crouch / slide / prone)."))
        self.crouchAspectCard.titleLabel.setText(t("aim_crouch_aspect_threshold", "Crouch Aspect Threshold"))
        self.crouchAspectCard.contentLabel.setText(t("aim_crouch_aspect_desc", "box_w / box_h above which player is treated as crouching. Default 1.2×."))
        self.targetClassCard.titleLabel.setText(t("aim_target_class_ids", "Target Classes"))
        self.targetClassCard.contentLabel.setText(t("aim_target_class_ids_desc",
            "Choose which detected classes count as a valid aim target (e.g. never aim at a teammate class). All checked = no restriction."))

        reset_items(self.aimPartCombo, [t("head"), t("body"), t("custom", "Custom")])
