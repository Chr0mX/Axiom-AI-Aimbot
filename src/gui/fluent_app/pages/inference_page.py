# inference_page.py
"""Inference Page - FOV, Detection, General Parameters, Inference Performance"""

from PyQt6.QtCore import Qt
from core.config import EXTERNAL_CAPTURE_METHODS
from core import fov_mode as _fov_mode
from core.detect_mode import MODES as _DETECT_MODES, apply_mode, mode_from_config, reduced_rate_ignored
from qfluentwidgets import (
    FluentIcon, SegmentedWidget, ComboBox,
)
from ..components.ui_kit import SettingCard, SwitchSettingCard, SettingCardGroup
from ..components.slider_spin_card import SliderSpinCard, SliderDoubleSpinCard

from ..base_page import BasePage
from ..language_manager import t


_FOV_MODES = _fov_mode.MODES        # off / fixed / adaptive / dynamic / anchor (core/fov_mode.py)

# "When Not Aiming" (core/detect_mode.py): labels in MODES order.
_DETECT_MODE_LABELS = ("Full speed", "Reduced speed", "Stop detecting")
_DETECT_MODE_DESC = ("What detection does while the aim key is not held. Full speed: keep detecting. "
                     "Reduced speed: detect only every 50 ms to save resources. "
                     "Stop detecting: nothing runs until you aim.")
_DETECT_MODE_IGNORED = "(Reduced speed is ignored while Always Aim or Always Auto-Fire is on.)"


# Anchor FOV (core/anchor_fov.py) cards: one table drives construction, wiring, loading,
# visibility and retranslation.  kind: combo / slider / switch.  For sliders `scale` converts
# the slider integer to the config value (cfg = v / scale); `ints` keeps config ints.
_AFOV_GROUPS = (
    ("afovAnchorGroup", "afov_group_anchor", "FOV: Anchor"),
    ("afovMoveGroup", "afov_group_move", "FOV: Movement"),
    ("afovRadiusGroup", "afov_group_radius", "FOV: Radius"),
    ("afovLostGroup", "afov_group_lost", "FOV: Lost"),
)
_AFOV_CARDS = (
    # attr, group, kind, config field, i18n key, title, description, extra
    ("afovSourceCard", "afovAnchorGroup", "combo", "afov_source", "afov_source", "Anchor Source",
     "Detection: the detected object that is the current target. Tracker: the tracking system's position for the lock (smoother, survives short detection gaps). Manual: a fixed point.",
     (("detection", "afov_source_detection", "Detection"), ("tracker", "afov_source_tracker", "Tracker"),
      ("manual", "afov_source_manual", "Manual"))),
    ("afovPositionCard", "afovAnchorGroup", "combo", "afov_position", "afov_position", "Anchor Position",
     "Where on the box the anchor sits; fine-tune it with the offsets below.",
     (("center", "afov_pos_center", "Bounding Box Centre"), ("top", "afov_pos_top", "Top Centre"),
      ("bottom", "afov_pos_bottom", "Bottom Centre"))),
    ("afovOffsetXCard", "afovAnchorGroup", "slider", "afov_offset_x", "afov_offset_x", "Offset X",
     "Horizontal shift of the anchor, in pixels. With the Manual source: the distance from the crosshair.", (-1000, 1000, "px", 1)),
    ("afovOffsetYCard", "afovAnchorGroup", "slider", "afov_offset_y", "afov_offset_y", "Offset Y",
     "Vertical shift of the anchor, in pixels (positive = down). With the Manual source: the distance from the crosshair.", (-1000, 1000, "px", 1)),
    ("afovFollowCard", "afovMoveGroup", "slider", "afov_follow_speed", "afov_follow_speed", "Follow Speed",
     "How quickly the FOV centre closes in on the anchor (per second). Higher = tighter, lower = floatier.",
     (1, 100, "/s", 1)),
    # Smart Centre Tracking (core/fov_centre.py): the centre only, never the radius.
    ("afovSmartTrackCard", "afovMoveGroup", "switch", "afov_smart_tracking", "afov_smart_tracking", "Smart Centre Tracking",
     "A steadier, lower-lag FOV centre: one adaptive follow stage (calmer on a still or unreliable target, quicker on a fast one) and a small bounded lead from the tracker's velocity that fades on stops, reversals, target switches and reacquisition. Never changes the FOV size. Off = the original centre movement.", None),
    ("afovRadiusModeCard", "afovRadiusGroup", "combo", "afov_radius_mode", "afov_radius_mode", "Radius Control",
     "Distance Adaptive: the FOV is tight while the target is near the crosshair and widens as it moves away (Minimum Size, Shrink and Recovery Duration set the limits and speed). Fixed: always the FOV Width.",
     (("distance", "afov_radius_distance", "Distance Adaptive"), ("fixed", "afov_radius_fixed", "Fixed"))),
    # Adaptive / Dynamic only (core/ai_loop_utils.py): Automatic = their own radius logic, Distance = Anchor's rule.
    ("afovRadiusControlCard", "afovRadiusGroup", "combo", "fov_radius_control", "fov_radius_control", "Radius Control",
     "Automatic: the Adaptive / Dynamic radius as before (see Smart Radius Control). Distance Adaptive: the FOV is tight while the target is near the crosshair and widens as it moves away (Minimum Size, Shrink and Recovery Duration set the limits and speed). Fixed: never shrinks, always the FOV Width.",
     (("auto", "fov_radius_control_auto", "Automatic"), ("distance", "fov_radius_control_distance", "Distance Adaptive"),
      ("fixed", "fov_radius_control_fixed", "Fixed"))),
    ("afovShrinkStartCard", "afovRadiusGroup", "slider", "afov_shrink_start", "afov_shrink_start", "Shrink Start Distance",
     "Target distance from the crosshair (as a share of the configured FOV) up to which the FOV stays at its minimum size.", (0, 200, "%", 100)),
    ("afovExpandEndCard", "afovRadiusGroup", "slider", "afov_expand_end", "afov_expand_end", "Full Expansion Distance",
     "Target distance from the crosshair at which the FOV is back at its full configured size.", (5, 200, "%", 100)),
    ("afovLostCard", "afovLostGroup", "combo", "afov_lost_behavior", "afov_lost_behavior", "Lost Target Behaviour",
     "Hold: keep the last FOV position. Return to Centre: glide back to the crosshair. Search: stay and expand the FOV, then go to the closest target it finds.",
     (("hold", "afov_lost_hold", "Hold"), ("return", "afov_lost_return", "Return to Centre"),
      ("search", "afov_lost_search", "Search (Expand)"))),
    ("afovSearchRadiusCard", "afovLostGroup", "slider", "afov_search_radius_pct", "afov_search_radius", "Search Radius",
     "How far the FOV grows while it searches, as a share of its normal size (100 % = no growth). While searching, the FOV goes to the target closest to the crosshair that it finds.", (100, 400, "%", 1)),
    # Smart Radius Control (core/fov_radius.py): Adaptive / Dynamic only, in the FOV: Radius group.
    ("afovSmartCard", "afovRadiusGroup", "switch", "fov_smart_radius", "fov_smart_radius", "Smart Radius Control",
     "Adaptive and Dynamic only. A steadier radius: hysteresis against flicker around the thresholds, separate shrink / expand smoothing, a hold during short detection loss, and a radius that never leaves the target outside. Off = the original radius behaviour.", None),
    ("afovMaxSizeCard", "afovRadiusGroup", "slider", "fov_max_size_pct", "fov_max_size_pct", "FOV Max Size",
     "Largest radius while a target is locked, as a share of the configured FOV. 100 % = no limit (the minimum is FOV Min Size).", (10, 100, "%", 1)),
    ("afovAdaptShrinkCard", "afovRadiusGroup", "slider", "fov_adaptive_shrink_pct", "fov_adaptive_shrink_pct", "Shrink Zone",
     "Adaptive: a target closer to the crosshair than this (share of the configured FOV half-width) lets the FOV shrink fully.", (5, 90, "%", 1)),
    ("afovAdaptExpandCard", "afovRadiusGroup", "slider", "fov_adaptive_expand_pct", "fov_adaptive_expand_pct", "Expand Zone",
     "Adaptive: a target farther from the crosshair than this opens the FOV fully. Between the two zones the radius follows the distance.", (10, 100, "%", 1)),
    ("afovSmoothCard", "afovRadiusGroup", "slider", "fov_radius_smoothing_ms", "fov_radius_smoothing", "Radius Smoothing",
     "How much the radius target is smoothed before the FOV follows it (shrinking; expanding is about four times quicker). Higher = calmer, lower = more reactive.", (0, 1000, "ms", 1)),
    ("afovHorizonCard", "afovRadiusGroup", "slider", "fov_dynamic_horizon_ms", "fov_dynamic_horizon", "Boundary Reaction Time",
     "Dynamic: the FOV opens when the target would reach its edge within this time at its outward speed.", (100, 1500, "ms", 1)),
)
_SMART_CARDS = ("afovSmartCard", "afovMaxSizeCard", "afovAdaptShrinkCard", "afovAdaptExpandCard",
                "afovSmoothCard", "afovHorizonCard")

# (i18n key, English title, English description) per Anchor Prediction card —
# one table used both when the cards are built and by retranslateUi().
_ANCHOR_TEXT = {
    "anchorEnableCard": ("anchor_enabled", "Enable Box Prediction",
                         "Predict where the locked target's box will be a moment from now, and let that nudge the Adaptive/Dynamic FOV and help re-find the lock. Off = everything behaves exactly as before. This is separate from the Aim Lead (aim point, Aim page); the estimator is tuned on the Aim page under Anchor Estimator."),
    "anchorHorizonCard": ("anchor_horizon", "FOV Prediction Horizon",
                          "How far ahead the FOV / lock layer predicts the box (~100 ms). The Aim Lead has its own, much shorter horizon on the Aim page."),
    "anchorEstHintCard": ("anchor_est_hint", "Estimator Tuning",
                          "Mode, strength, smoothing, acceleration, confidence, history and the distance limit are set once, on the Aim page under Anchor Estimator."),
    "anchorInflAdaptiveCard": ("anchor_fov_influence_adaptive", "Prediction Influence on Adaptive FOV",
                               "How strongly the prediction opens the Adaptive FOV early for a target heading for its edge. 0 = ignore the prediction"),
    "anchorInflDynamicCard": ("anchor_fov_influence_dynamic", "Prediction Influence on Dynamic FOV",
                              "How strongly the predicted speed/direction change feeds the Dynamic FOV. 0 = ignore the prediction"),
}


def _tip(card, text):
    """Description line plus a hover tooltip carrying the same explanation."""
    card.setToolTip(text)


class InferencePage(BasePage):
    """Inference Settings Page — FOV, Detection, General Parameters, Inference Performance"""

    def __init__(self, parent=None):
        super().__init__("tab_inference", parent)
        self._config = None
        self._isLoadingConfig = False
        self._initWidgets()
        self._initLayout()
        self._connectSignals()
        self._markAdvancedCards()
        self.addAdvancedSwitch()

    def setConfig(self, config):
        self._config = config
        if hasattr(self, 'detectRangeCard') and self._config:
            max_h = max(1080, self._config.height)
            self.detectRangeCard.slider.setMaximum(max_h)
            self.detectRangeCard.spinBox.setMaximum(max_h)
        self._loadFromConfig()

    def showEvent(self, event):
        super().showEvent(event)
        if self._config and hasattr(self, 'detectModeCombo'):
            self._syncDetectModeCombo()

    # ──────────────────────────────────────────────
    # Widget initialisation
    # ──────────────────────────────────────────────

    def _initWidgets(self):
        # === FOV & Detection Range ===
        self.fovGroup = SettingCardGroup(t("fov_and_detect_range"), self.scrollWidget)

        self.fovCard = SliderSpinCard(
            FluentIcon.ZOOM,
            t("fov_size"),
            50, 500,
            description="",
            parent=self.fovGroup
        )

        # Independent from fovCard/fov_size — equal by default (a square,
        # matching pre-rectangle-support behavior), but can diverge to make
        # the FOV a rectangle (or, with fovCircleCard on, an ellipse). See
        # ai_loop_utils.filter_boxes_by_fov().
        self.fovHeightCard = SliderSpinCard(
            FluentIcon.ZOOM,
            t("fov_height", "FOV Height"),
            50, 500,
            description="",
            parent=self.fovGroup
        )

        self.fovFollowCard = SwitchSettingCard(
            FluentIcon.MOVE,
            t("fov_follow_mouse"),
            "",
            parent=self.fovGroup
        )

        self.fovCircleCard = SwitchSettingCard(
            FluentIcon.REMOVE,
            t("fov_circle_filter", "Circular FOV Filter"),
            t("fov_circle_filter_desc", "Only track targets inside the FOV ellipse — a circle when Width equals Height — instead of the full rectangular region"),
            parent=self.fovGroup
        )

        # Shrinks the FOV to fovMinSizeCard's percentage (both axes, so a
        # rectangle/ellipse keeps its aspect ratio) while a target is
        # locked, so a random target near the edge of the normally-larger
        # FOV can't steal the lock mid-engagement. The two value cards are
        # only meaningful while this is on — see _updateFovReduceVisibility().
        self.fovShrinkGroup = SettingCardGroup(t("fov_shrinking", "FOV Shrinking"), self.scrollWidget)
        self.advFovGroup = SettingCardGroup(t("advanced_fov", "Advanced FOV"), self.scrollWidget)

        self.fovModeCombo = ComboBox()
        self.fovModeCombo.addItems([
            t("fov_mode_off", "Off"),
            t("fov_mode_fixed", "Fixed"),
            t("fov_mode_adaptive", "Adaptive"),
            t("fov_mode_dynamic", "Dynamic"),
            t("fov_mode_anchor", "Anchor"),
        ])
        self.fovModeCombo.setMinimumWidth(130)
        self.fovModeCard = SettingCard(
            FluentIcon.ZOOM,
            t("fov_mode", "FOV Mode"),
            self._fovModeDesc(),
            self.fovShrinkGroup
        )
        self.fovModeCard.hBoxLayout.addWidget(self.fovModeCombo, 0)
        self.fovModeCard.hBoxLayout.addSpacing(16)

        self.fovDynSafeCard = SwitchSettingCard(
            FluentIcon.ZOOM,
            t("fov_dynamic_safeguards", "Dynamic Safeguards"),
            t("fov_dynamic_safeguards_desc", "Dynamic mode only. Never shrink past what the target's distance from the FOV edge allows, and don't trust speed/direction until the lock has settled (about 0.5 s)."),
            parent=self.fovShrinkGroup
        )
        # Follow layer (core/anchor_fov.py follow_active): Adaptive/Dynamic keep the size, the centre follows.
        self.fovMoveTargetCard = SwitchSettingCard(
            FluentIcon.ZOOM,
            t("fov_follow_enabled", "Move FOV With Target"),
            t("fov_follow_enabled_desc", "Adaptive and Dynamic only. The FOV centre also follows the target (Anchor, Movement and Lost settings below); its size still comes from the mode. Off = the FOV stays centred on the crosshair."),
            parent=self.fovShrinkGroup
        )

        self.fovMinSizeCard = SliderSpinCard(
            FluentIcon.ZOOM,
            t("fov_min_size_pct", "FOV Min Size"),
            1, 100,
            suffix="%",
            description=t("fov_min_size_pct_desc", "How much to shrink the FOV to, as a percentage of FOV Width/Height, while a target is locked"),
            parent=self.fovShrinkGroup
        )

        self.fovMinSizeDurationCard = SliderDoubleSpinCard(
            FluentIcon.HISTORY,
            t("fov_min_size_duration", "FOV Min Size Duration"),
            0.0, 10.0,
            decimals=1,
            step=0.1,
            suffix="s",
            description=t("fov_min_size_duration_desc", "How long it takes the FOV to gradually shrink down to FOV Min Size after a target is acquired, then holds there for the rest of the engagement (0 = shrinks instantly)"),
            parent=self.fovShrinkGroup
        )

        # --- Anchor Prediction (core/anchor_prediction.py) ---
        self.anchorGroup = SettingCardGroup(t("anchor_prediction", "Anchor Box Prediction"), self.scrollWidget)

        def _at(attr, field):
            return t(_ANCHOR_TEXT[attr][0], _ANCHOR_TEXT[attr][1]) if field == 1 else \
                t(_ANCHOR_TEXT[attr][0] + "_desc", _ANCHOR_TEXT[attr][2])

        self.anchorEnableCard = SwitchSettingCard(
            FluentIcon.ROBOT, _at("anchorEnableCard", 1), _at("anchorEnableCard", 2), parent=self.anchorGroup)
        self.anchorHorizonCard = SliderSpinCard(
            FluentIcon.HISTORY, _at("anchorHorizonCard", 1), 20, 500, suffix="ms",
            description=_at("anchorHorizonCard", 2), parent=self.anchorGroup)
        self.anchorEstHintCard = SettingCard(
            FluentIcon.INFO, _at("anchorEstHintCard", 1), _at("anchorEstHintCard", 2), self.anchorGroup)
        self.anchorInflAdaptiveCard = SliderSpinCard(
            FluentIcon.ZOOM, _at("anchorInflAdaptiveCard", 1), 0, 100, suffix="%",
            description=_at("anchorInflAdaptiveCard", 2), parent=self.anchorGroup)
        self.anchorInflDynamicCard = SliderSpinCard(
            FluentIcon.ZOOM, _at("anchorInflDynamicCard", 1), 0, 100, suffix="%",
            description=_at("anchorInflDynamicCard", 2), parent=self.anchorGroup)

        # --- Anchor FOV (core/anchor_fov.py): built from _AFOV_GROUPS / _AFOV_CARDS ---
        for gattr, gkey, gtitle in _AFOV_GROUPS:
            setattr(self, gattr, SettingCardGroup(t(gkey, gtitle), self.scrollWidget))
        for attr, gattr, kind, field, key, title, desc, extra in _AFOV_CARDS:
            group = getattr(self, gattr)
            if kind == 'combo':
                combo = ComboBox()
                combo.addItems([t(k, d) for _v, k, d in extra])
                combo.setMinimumWidth(180)
                card = SettingCard(FluentIcon.ZOOM, t(key, title), t(key + "_desc", desc), group)
                card.hBoxLayout.addWidget(combo, 0)
                card.hBoxLayout.addSpacing(16)
                card.combo = combo
            elif kind == 'switch':
                card = SwitchSettingCard(FluentIcon.ZOOM, t(key, title), t(key + "_desc", desc), parent=group)
            else:
                lo, hi, suffix, _scale = extra
                card = SliderSpinCard(FluentIcon.ZOOM, t(key, title), lo, hi, suffix=suffix,
                                      description=t(key + "_desc", desc), parent=group)
            setattr(self, attr, card)

        # --- Advanced FOV ---
        self.fovRecoveryCard = SliderSpinCard(
            FluentIcon.SPEED_HIGH,
            t("fov_recovery_duration", "FOV Recovery Duration"),
            0, 3000, suffix="ms",
            description=t("fov_recovery_duration_desc", "How long the FOV takes to grow from its minimum back to full size (also the speed limit for Adaptive/Dynamic expansion). Controls HOW FAST it recovers. 0 = instant."),
            parent=self.advFovGroup
        )
        self.fovRetentionCard = SwitchSettingCard(
            FluentIcon.PIN,
            t("fov_retention", "Keep Lock Outside Shrunk FOV"),
            t("fov_retention_desc", "Keep tracking a locked target that drifts outside the shrunk FOV (no aiming there) instead of dropping it. Needs Sticky Target Lock. Rivals can't take the lock meanwhile."),
            parent=self.advFovGroup
        )
        self.fovRetentionPctCard = SliderSpinCard(
            FluentIcon.ZOOM,
            t("fov_retention_pct", "Retention FOV Size"),
            100, 400, suffix="%",
            description=t("fov_retention_pct_desc", "How far outside the shrunk FOV a lock is kept, as % of FOV Width/Height. 100% = the full original FOV."),
            parent=self.advFovGroup
        )

        # The lock timing / confidence / switching settings (Min Lock Duration, Tracking Confidence, Switch
        # Threshold, Reacquire Radius, Lost Target Timeout) live with Sticky Target Lock on the Aim page;
        # only the FOV retention below needs a pointer to it.
        self.stickyHintCard = SettingCard(
            FluentIcon.INFO,
            t("tracking_needs_sticky", "Needs Sticky Target Lock"),
            t("tracking_needs_sticky_desc", "Keeping a lock outside the shrunk FOV needs Sticky Target Lock - turn it on under Target Tracking on the Aim page, where the other lock settings are too."),
            self.advFovGroup
        )

        self.detectRangeCard = SliderSpinCard(
            FluentIcon.FULL_SCREEN,
            t("detect_range_size"),
            100, 1080,
            description=t("detect_range_note"),
            parent=self.fovGroup
        )

        for _c in (self.fovModeCard, self.fovMoveTargetCard, self.fovDynSafeCard, self.fovMinSizeCard, self.fovMinSizeDurationCard,
                   self.fovRecoveryCard, self.fovRetentionCard, self.fovRetentionPctCard, self.stickyHintCard):
            _tip(_c, _c.contentLabel.text())

        # === Detection Settings ===
        self.generalGroup = SettingCardGroup(t("inference_general_params", "Detection Settings"), self.scrollWidget)

        self.detectIntervalCard = SliderSpinCard(
            FluentIcon.SPEED_HIGH,
            t("detect_interval"),
            1, 100,
            suffix="ms",
            description="",
            parent=self.generalGroup
        )

        self.confidenceCard = SliderSpinCard(
            FluentIcon.CERTIFICATE,
            t("min_confidence"),
            1, 100,
            suffix="%",
            description="",
            parent=self.generalGroup
        )

        self.semanticFilterCard = SwitchSettingCard(
            FluentIcon.FILTER,
            t("semantic_filter_enabled", "Semantic FP Filter"),
            t("semantic_filter_desc", "Discard trees, vehicles, and HUD elements by class name and geometry"),
            parent=self.generalGroup
        )

        # One choice instead of the former idle switch + the web-only keep-detecting switch
        # (core/detect_mode.py): full speed / reduced speed / stop while the aim key is not held.
        self.detectModeCombo = ComboBox()
        self.detectModeCombo.addItems(_DETECT_MODE_LABELS)
        self.detectModeCombo.setMinimumWidth(170)
        self.detectModeCard = SettingCard(
            FluentIcon.SPEED_MEDIUM,
            t("detect_mode", "When Not Aiming"),
            t("detect_mode_desc", _DETECT_MODE_DESC),
            self.generalGroup
        )
        self.detectModeCard.hBoxLayout.addWidget(self.detectModeCombo, 0)
        self.detectModeCard.hBoxLayout.addSpacing(16)

        self.singleTargetCard = SwitchSettingCard(
            FluentIcon.PEOPLE,
            t("single_target_mode"),
            "",
            parent=self.generalGroup
        )

        self.secondInferSegment = SegmentedWidget()
        self.secondInferSegment.addItem("off",     t("weapon_detect_off", "Off"))
        self.secondInferSegment.addItem("v1_ocr",  t("weapon_detect_v1_ocr", "V1 OCR"))
        self.secondInferSegment.addItem("v2_onnx", t("weapon_detect_v2_onnx", "V2 ONNX"))
        self.secondInferCard = SettingCard(
            FluentIcon.DOCUMENT,
            t("weapon_detection_method", "Weapon Detection Method"),
            t("weapon_detection_method_desc", "Off / OCR (PaddleOCR) / ONNX (HUD weapon detector)"),
            self.generalGroup,
        )
        self.secondInferCard.hBoxLayout.addWidget(self.secondInferSegment, 0, Qt.AlignmentFlag.AlignRight)
        self.secondInferCard.hBoxLayout.addSpacing(16)

    # ──────────────────────────────────────────────
    # Layout
    # ──────────────────────────────────────────────

    def _initLayout(self):
        self.fovGroup.addSettingCard(self.fovCard)
        self.fovGroup.addSettingCard(self.fovHeightCard)
        self.fovGroup.addSettingCard(self.fovFollowCard)
        self.fovGroup.addSettingCard(self.fovCircleCard)
        self.fovGroup.addSettingCard(self.detectRangeCard)
        self.addContent(self.fovGroup)

        self.fovShrinkGroup.addSettingCard(self.fovModeCard)
        self.fovShrinkGroup.addSettingCard(self.fovMoveTargetCard)
        self.addContent(self.fovShrinkGroup)

        for gattr, _gk, _gt in _AFOV_GROUPS:
            group = getattr(self, gattr)
            for attr, cg, *_rest in _AFOV_CARDS:
                if cg == gattr and attr not in _SMART_CARDS:
                    group.addSettingCard(getattr(self, attr))
            if gattr == "afovRadiusGroup":
                # FOV: Radius also holds the size limits every shrinking mode uses (Fixed / Adaptive / Dynamic),
                # then Smart Radius Control and its tuning.
                for card in (self.fovDynSafeCard, self.fovMinSizeCard, self.fovMinSizeDurationCard,
                             self.fovRecoveryCard):
                    group.addSettingCard(card)
                for attr in _SMART_CARDS:
                    group.addSettingCard(getattr(self, attr))
            self.addContent(group)

        for card in (self.anchorEnableCard, self.anchorHorizonCard, self.anchorEstHintCard,
                     self.anchorInflAdaptiveCard, self.anchorInflDynamicCard):
            self.anchorGroup.addSettingCard(card)
        self.addContent(self.anchorGroup)

        self.advFovGroup.addSettingCard(self.fovRetentionCard)
        self.advFovGroup.addSettingCard(self.fovRetentionPctCard)
        self.advFovGroup.addSettingCard(self.stickyHintCard)
        self.addContent(self.advFovGroup)

        self.generalGroup.addSettingCard(self.detectIntervalCard)
        self.generalGroup.addSettingCard(self.confidenceCard)
        self.generalGroup.addSettingCard(self.semanticFilterCard)
        self.generalGroup.addSettingCard(self.detectModeCard)
        self.generalGroup.addSettingCard(self.singleTargetCard)
        self.generalGroup.addSettingCard(self.secondInferCard)
        self.addContent(self.generalGroup)

        self.scrollLayout.addStretch(1)

    # ──────────────────────────────────────────────
    # Signal connections
    # ──────────────────────────────────────────────

    def _markAdvancedCards(self):
        """Fine-tuning cards that only show with the global "Show advanced settings" switch
        (components/advanced.py). Their values are never touched; the page's own visibility
        rules keep working underneath."""
        self.markAdvancedAttrs(*"""
anchorInflAdaptiveCard anchorInflDynamicCard
            fovRecoveryCard advFovGroup
            afovMaxSizeCard afovAdaptShrinkCard afovAdaptExpandCard afovSmoothCard afovHorizonCard
            """.split())

    def _connectSignals(self):
        self.fovCard.valueChanged.connect(self._onFovChanged)
        self.fovHeightCard.valueChanged.connect(self._onFovHeightChanged)
        self.fovFollowCard.checkedChanged.connect(self._onFovFollowChanged)
        self.fovCircleCard.checkedChanged.connect(self._onFovCircleChanged)
        self.fovMinSizeCard.valueChanged.connect(self._onFovMinSizeChanged)
        self.fovMinSizeDurationCard.valueChanged.connect(self._onFovMinSizeDurationChanged)
        self.fovModeCombo.currentIndexChanged.connect(self._onFovModeChanged)
        self.fovDynSafeCard.checkedChanged.connect(lambda v: self._setCfg('fov_dynamic_safeguards', bool(v)))
        self.fovMoveTargetCard.checkedChanged.connect(lambda v: self._onFovMoveTargetChanged(bool(v)))
        for attr, _g, kind, field, _k, _t, _d, extra in _AFOV_CARDS:
            card = getattr(self, attr)
            if kind == 'combo':
                card.combo.currentIndexChanged.connect(
                    lambda i, f=field, vals=[v for v, _a, _b in extra]: self._onAfovComboChanged(f, vals, i))
            elif kind == 'switch':
                card.checkedChanged.connect(lambda v, f=field: self._onAfovSwitchChanged(f, bool(v)))
            else:
                scale = extra[3]
                card.valueChanged.connect(
                    lambda v, f=field, sc=scale: self._setCfg(f, (v / sc) if sc != 1 else v))
        self.anchorEnableCard.checkedChanged.connect(self._onAnchorEnableChanged)
        self.anchorHorizonCard.valueChanged.connect(lambda v: self._setCfg('anchor_horizon_ms', float(v)))
        self.anchorInflAdaptiveCard.valueChanged.connect(lambda v: self._setCfg('anchor_fov_influence_adaptive', v / 100.0))
        self.anchorInflDynamicCard.valueChanged.connect(lambda v: self._setCfg('anchor_fov_influence_dynamic', v / 100.0))
        self.fovRecoveryCard.valueChanged.connect(lambda v: self._setCfg('fov_recovery_duration_ms', int(v)))
        self.fovRetentionCard.checkedChanged.connect(self._onFovRetentionChanged)
        self.fovRetentionPctCard.valueChanged.connect(lambda v: self._setCfg('fov_retention_pct', float(v)))
        self.detectRangeCard.valueChanged.connect(self._onDetectRangeChanged)

        self.detectIntervalCard.valueChanged.connect(self._onDetectIntervalChanged)
        self.confidenceCard.valueChanged.connect(self._onConfidenceChanged)
        self.semanticFilterCard.checkedChanged.connect(self._onSemanticFilterChanged)
        self.detectModeCombo.currentIndexChanged.connect(self._onDetectModeChanged)
        self.singleTargetCard.checkedChanged.connect(self._onSingleTargetChanged)


        self.secondInferSegment.currentItemChanged.connect(self._onSecondInferChanged)

    # ──────────────────────────────────────────────
    # Config load
    # ──────────────────────────────────────────────

    def _loadFromConfig(self):
        if not self._config:
            return
        self._isLoadingConfig = True
        try:
            self.fovCard.setValue(self._config.fov_size)
            self.fovHeightCard.setValue(int(getattr(self._config, 'fov_height', self._config.fov_size)))
            self.fovFollowCard.setChecked(self._config.fov_follow_mouse)
            self.fovCircleCard.setChecked(bool(getattr(self._config, 'fov_circle_filter_enabled', False)))
            self.fovMinSizeCard.setValue(int(getattr(self._config, 'fov_min_size_pct', 50.0)))
            self.fovMinSizeDurationCard.setValue(float(getattr(self._config, 'fov_min_size_duration', 1.0)))
            self.fovModeCombo.setCurrentIndex(_FOV_MODES.index(_fov_mode.mode_from_config(self._config)))
            self.fovDynSafeCard.setChecked(bool(getattr(self._config, 'fov_dynamic_safeguards', False)))
            self.fovMoveTargetCard.setChecked(bool(getattr(self._config, 'fov_follow_enabled', False)))
            for attr, _g, kind, field, _k, _t, _d, extra in _AFOV_CARDS:
                card, val = getattr(self, attr), getattr(self._config, field, None)
                if kind == 'combo':
                    vals = [v for v, _a, _b in extra]
                    card.combo.setCurrentIndex(vals.index(val) if val in vals else 0)
                elif kind == 'switch':
                    card.setChecked(bool(val))
                else:
                    sc = extra[3]
                    card.setValue(int(round(float(val if val is not None else 0) * sc)))
            self.anchorEnableCard.setChecked(bool(getattr(self._config, 'anchor_enabled', False)))
            self.anchorHorizonCard.setValue(int(round(float(getattr(self._config, 'anchor_horizon_ms', 100.0)))))
            self.anchorInflAdaptiveCard.setValue(int(round(float(getattr(self._config, 'anchor_fov_influence_adaptive', 0.5)) * 100)))
            self.anchorInflDynamicCard.setValue(int(round(float(getattr(self._config, 'anchor_fov_influence_dynamic', 0.5)) * 100)))
            self.fovRecoveryCard.setValue(int(getattr(self._config, 'fov_recovery_duration_ms', 400)))
            self.fovRetentionCard.setChecked(bool(getattr(self._config, 'fov_retention_enabled', False)))
            self.fovRetentionPctCard.setValue(int(round(float(getattr(self._config, 'fov_retention_pct', 100.0)))))
            self._updateFovReduceVisibility()
            self.detectRangeCard.setValue(self._config.detect_range_size)

            interval_ms = int(round(self._config.detect_interval * 1000))
            self.detectIntervalCard.setValue(interval_ms)
            confidence_pct = int(round(self._config.min_confidence * 100))
            self.confidenceCard.setValue(confidence_pct)
            self.semanticFilterCard.setChecked(bool(getattr(self._config, 'detect_semantic_filter_enabled', False)))

            self._syncDetectModeCombo()
            self.singleTargetCard.setChecked(getattr(self._config, 'single_target_mode', False))


            mode = getattr(self._config, 'second_inference_mode', 'off')
            self.secondInferSegment.setCurrentItem(mode if mode in ("off", "v1_ocr", "v2_onnx") else "off")

            # Apply initial screenshot-method effect on fov_follow visibility
            method = getattr(self._config, 'screenshot_method', 'mss')
            self._applyScreenshotMethodEffect(method)
        finally:
            self._isLoadingConfig = False


    # ──────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────

    def _updateFovReduceVisibility(self):
        """Hide the shrink-only cards unless a shrinking FOV mode is chosen — hidden, not greyed
        out, to keep the FOV group uncluttered when the feature isn't in use."""
        mode = _fov_mode.mode_from_config(self._config) if self._config else _fov_mode.OFF
        self.fovModeCard.setVisible(True)
        self.fovMoveTargetCard.setVisible(mode in (_fov_mode.ADAPTIVE, _fov_mode.DYNAMIC))
        self.fovDynSafeCard.setVisible(mode == 'dynamic')
        # Min Size / Durations / Recovery live in the FOV: Radius group (_updateAnchorFovVisibility).
        self._updateTrackingVisibility()
        self._updateAnchorVisibility()
        self._updateAnchorFovVisibility()

    def _updateAnchorFovVisibility(self):
        """The FOV groups, per mode (hidden, not greyed out). Anchor: all four. Adaptive/Dynamic with
        Move FOV With Target on: Anchor, Movement and Lost (the size comes from the mode). FOV: Radius
        shows for every shrinking mode (Min Size / Durations / Recovery) and Anchor (Radius Control)."""
        if not self._config:
            return
        mode = _fov_mode.mode_from_config(self._config)
        anchor = mode == 'anchor'
        shrink = mode in _fov_mode.SHRINK_MODES
        follow = mode in (_fov_mode.ADAPTIVE, _fov_mode.DYNAMIC) and bool(getattr(self._config, 'fov_follow_enabled', False))
        ctl = anchor or follow
        manual = str(getattr(self._config, 'afov_source', 'detection')) == 'manual'
        for gattr in ("afovAnchorGroup", "afovMoveGroup", "afovLostGroup"):
            getattr(self, gattr).setVisible(ctl)
        self.afovRadiusGroup.setVisible(anchor or shrink)
        self.afovPositionCard.setVisible(ctl and not manual)
        dist = str(getattr(self._config, 'afov_radius_mode', 'distance')) == 'distance'
        search = str(getattr(self._config, 'afov_lost_behavior', 'hold')) == 'search'
        adaptive_dynamic = mode in (_fov_mode.ADAPTIVE, _fov_mode.DYNAMIC)
        # Adaptive/Dynamic Radius Control: Distance Adaptive reuses Anchor's distance rule, Fixed never
        # shrinks; both replace Smart Radius Control and its tuning (Automatic only).
        rc = str(getattr(self._config, 'fov_radius_control', 'auto')) if adaptive_dynamic else 'auto'
        ad_dist = rc == 'distance'
        ad_fixed = rc == 'fixed'
        self.afovSearchRadiusCard.setVisible(ctl and search)
        self.afovRadiusModeCard.setVisible(anchor)
        self.afovRadiusControlCard.setVisible(adaptive_dynamic)
        self.afovShrinkStartCard.setVisible((anchor and dist) or ad_dist)
        self.afovExpandEndCard.setVisible((anchor and dist) or ad_dist)
        # Distance Adaptive reuses the shared shrink settings (minimum size and the two durations);
        # Fixed has no shrinking, so none of them applies.
        reuse = (shrink and not ad_fixed) or (anchor and dist)
        self.fovMinSizeCard.setVisible(reuse)
        self.fovMinSizeDurationCard.setVisible(reuse)
        self.fovRecoveryCard.setVisible(reuse)
        # Smart Radius Control: the switch for Adaptive/Dynamic in Automatic, its tuning only while on
        # (Shrink/Expand Zone are Adaptive's distance thresholds, the Boundary Reaction Time is Dynamic's).
        auto = adaptive_dynamic and rc == 'auto'
        smart = auto and bool(getattr(self._config, 'fov_smart_radius', False))
        self.afovSmartCard.setVisible(auto)
        self.afovMaxSizeCard.setVisible(smart)
        self.afovSmoothCard.setVisible(smart)
        self.afovAdaptShrinkCard.setVisible(smart and mode == _fov_mode.ADAPTIVE)
        self.afovAdaptExpandCard.setVisible(smart and mode == _fov_mode.ADAPTIVE)
        self.afovHorizonCard.setVisible(smart and mode == _fov_mode.DYNAMIC)
        self.fovDynSafeCard.setVisible(mode == _fov_mode.DYNAMIC and auto)

    def _onFovMoveTargetChanged(self, checked):
        self._setCfg('fov_follow_enabled', bool(checked))
        self._updateAnchorFovVisibility()

    def _onAfovComboChanged(self, field, values, index):
        if self._config and not self._isLoadingConfig and 0 <= index < len(values):
            setattr(self._config, field, values[index])
        self._updateAnchorFovVisibility()

    def _onAfovSwitchChanged(self, field, checked):
        self._setCfg(field, checked)
        self._updateAnchorFovVisibility()

    def _updateAnchorVisibility(self):
        """Anchor Box Prediction shows only what is FOV-specific, and only while it acts (hidden,
        not greyed out): the horizon and the estimator hint with the master switch, and only the
        influence of the current shrink mode (Fixed and Anchor FOV have none). The estimator
        tuning itself lives on the Aim page (Anchor Estimator)."""
        if not self._config:
            return
        on = bool(getattr(self._config, 'anchor_enabled', False))
        shrink = _fov_mode.mode_from_config(self._config)
        fov_on = shrink in _fov_mode.SHRINK_MODES
        self.anchorHorizonCard.setVisible(on)
        self.anchorEstHintCard.setVisible(on)
        self.anchorInflAdaptiveCard.setVisible(on and fov_on and shrink == 'adaptive')
        self.anchorInflDynamicCard.setVisible(on and fov_on and shrink == 'dynamic')

    def _onAnchorEnableChanged(self, checked):
        self._setCfg('anchor_enabled', bool(checked))
        self._updateAnchorVisibility()

    def _updateTrackingVisibility(self):
        sticky = bool(getattr(self._config, 'sticky_lock_enabled', False)) if self._config else False
        fov_on_ = bool(self._config) and _fov_mode.shrinking(self._config)
        ret_on = bool(getattr(self._config, 'fov_retention_enabled', False)) if self._config else False
        self.fovRetentionCard.setVisible(sticky and fov_on_)
        self.fovRetentionPctCard.setVisible(sticky and fov_on_ and ret_on)
        self.advFovGroup.setVisible(fov_on_)   # hide the group when none of its cards apply
        self.stickyHintCard.setVisible(fov_on_ and not sticky)

    @staticmethod
    def _fovModeDesc():
        return t(
            "fov_mode_desc",
            "Off: the FOV does not change while a target is locked. Fixed: always shrink to FOV Min Size. "
            "Adaptive: shrink while the target is steady, confident and near the centre; grow when it nears "
            "the edge or tracking gets shaky. Dynamic: shrink while steady; grow on fast movement, sudden "
            "direction changes or unstable detections. Anchor: the FOV centre follows an anchor and its "
            "radius is set independently. Adaptive and Dynamic can also move the centre with Move FOV With Target "
            "and steady their radius with Smart Radius Control.")

    def _setCfg(self, name, value):
        if self._config and not self._isLoadingConfig:
            setattr(self._config, name, value)

    def _onFovRetentionChanged(self, checked):
        self._setCfg('fov_retention_enabled', bool(checked))
        self._updateTrackingVisibility()

    def _onFovModeChanged(self, index):
        if self._config and not self._isLoadingConfig and 0 <= index < len(_FOV_MODES):
            _fov_mode.apply_mode(self._config, _FOV_MODES[index])
            self._updateFovReduceVisibility()

    def _applyScreenshotMethodEffect(self, method: str):
        """Called by capture page (and on load) to sync fov_follow visibility."""
        # udp is the same class of external-source capture as uvc/ndi — the
        # desktop cursor position is meaningless against any of these feeds,
        # so fov_follow_mouse must be force-disabled for all three, not just
        # uvc/ndi.
        # Only the card is hidden: the saved setting is never rewritten (the runtime ignores it
        # for external feeds via ai_loop_utils.fov_follow_effective), so switching back to
        # mss/dxcam restores the user's choice.
        is_external = method in EXTERNAL_CAPTURE_METHODS
        self.fovFollowCard.setVisible(not is_external)

    # ──────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────

    def _onFovChanged(self, value):
        if self._config:
            self._config.fov_size = value

    def _onFovHeightChanged(self, value):
        if self._config:
            self._config.fov_height = value

    def _onFovFollowChanged(self, checked):
        if self._config:
            self._config.fov_follow_mouse = checked

    def _onFovCircleChanged(self, checked):
        if self._config:
            self._config.fov_circle_filter_enabled = bool(checked)

    def _onFovMinSizeChanged(self, value):
        if self._config:
            self._config.fov_min_size_pct = float(value)

    def _onFovMinSizeDurationChanged(self, value):
        if self._config:
            self._config.fov_min_size_duration = float(value)

    def _onDetectRangeChanged(self, value):
        if self._config:
            self._config.detect_range_size = value

    def _onDetectIntervalChanged(self, value):
        if self._config:
            self._config.detect_interval = value / 1000.0

    def _onConfidenceChanged(self, value):
        if self._config:
            self._config.min_confidence = value / 100.0

    def _onSemanticFilterChanged(self, checked):
        if self._config:
            self._config.detect_semantic_filter_enabled = bool(checked)

    def _syncDetectModeCombo(self):
        """Show the saved choice (no write)."""
        if not self._config:
            return
        mode = mode_from_config(self._config)
        self.detectModeCombo.blockSignals(True)
        self.detectModeCombo.setCurrentIndex(_DETECT_MODES.index(mode))
        self.detectModeCombo.blockSignals(False)
        # The reduced rate cannot apply under Always Aim / Always Auto-Fire: say so, don't rewrite it.
        note = _DETECT_MODE_IGNORED if reduced_rate_ignored(self._config) else ""
        self.detectModeCard.contentLabel.setText(t("detect_mode_desc", _DETECT_MODE_DESC) + (" " + note if note else ""))

    def _onDetectModeChanged(self, index):
        if self._config and not self._isLoadingConfig and 0 <= index < len(_DETECT_MODES):
            apply_mode(self._config, _DETECT_MODES[index])
            self._syncDetectModeCombo()

    def _onSingleTargetChanged(self, checked):
        if self._config:
            self._config.single_target_mode = checked

    def _onSecondInferChanged(self, key: str):
        if self._config:
            self._config.second_inference_mode = key

    # ──────────────────────────────────────────────
    # Retranslate
    # ──────────────────────────────────────────────

    def retranslateUi(self):
        super().retranslateUi()

        self.fovGroup.titleLabel.setText(t("fov_and_detect_range"))
        self.generalGroup.titleLabel.setText(t("inference_general_params", "Detection Settings"))

        self.fovCard.titleLabel.setText(t("fov_size"))
        self.fovHeightCard.titleLabel.setText(t("fov_height", "FOV Height"))
        self.fovFollowCard.titleLabel.setText(t("fov_follow_mouse"))
        self.fovCircleCard.titleLabel.setText(t("fov_circle_filter", "Circular FOV Filter"))
        self.fovCircleCard.contentLabel.setText(t("fov_circle_filter_desc", "Only track targets inside the FOV ellipse — a circle when Width equals Height — instead of the full rectangular region"))
        self.fovMinSizeCard.titleLabel.setText(t("fov_min_size_pct", "FOV Min Size"))
        self.fovMinSizeCard.contentLabel.setText(t("fov_min_size_pct_desc", "How much to shrink the FOV to, as a percentage of FOV Width/Height, while a target is locked"))
        self.fovMinSizeDurationCard.titleLabel.setText(t("fov_min_size_duration", "FOV Min Size Duration"))
        self.fovMinSizeDurationCard.contentLabel.setText(t("fov_min_size_duration_desc", "How long it takes the FOV to gradually shrink down to FOV Min Size after a target is acquired, then holds there for the rest of the engagement (0 = shrinks instantly)"))
        self.detectRangeCard.titleLabel.setText(t("detect_range_size"))
        self.detectRangeCard.contentLabel.setText(t("detect_range_note"))

        self.fovShrinkGroup.titleLabel.setText(t("fov_shrinking", "FOV Shrinking"))
        self.anchorGroup.titleLabel.setText(t("anchor_prediction", "Anchor Box Prediction"))
        for attr, (key, title, desc) in _ANCHOR_TEXT.items():
            card = getattr(self, attr)
            card.titleLabel.setText(t(key, title))
            card.contentLabel.setText(t(key + "_desc", desc))
        self.advFovGroup.titleLabel.setText(t("advanced_fov", "Advanced FOV"))
        self.fovModeCard.titleLabel.setText(t("fov_mode", "FOV Mode"))
        self.fovModeCard.contentLabel.setText(self._fovModeDesc())
        self.fovRetentionCard.titleLabel.setText(t("fov_retention", "Keep Lock Outside Shrunk FOV"))
        self.fovRetentionCard.contentLabel.setText(t("fov_retention_desc", "Keep tracking a locked target that drifts outside the shrunk FOV (no aiming there) instead of dropping it. Needs Sticky Target Lock. Rivals can't take the lock meanwhile."))
        self.fovRetentionPctCard.titleLabel.setText(t("fov_retention_pct", "Retention FOV Size"))
        self.fovRetentionPctCard.contentLabel.setText(t("fov_retention_pct_desc", "How far outside the shrunk FOV a lock is kept, as % of FOV Width/Height. 100% = the full original FOV."))
        self.fovMoveTargetCard.titleLabel.setText(t("fov_follow_enabled", "Move FOV With Target"))
        self.fovMoveTargetCard.contentLabel.setText(t("fov_follow_enabled_desc", "Adaptive and Dynamic only. The FOV centre also follows the target (Anchor, Movement and Lost settings below); its size still comes from the mode. Off = the FOV stays centred on the crosshair."))
        self.fovDynSafeCard.titleLabel.setText(t("fov_dynamic_safeguards", "Dynamic Safeguards"))
        self.fovDynSafeCard.contentLabel.setText(t("fov_dynamic_safeguards_desc", "Dynamic mode only. Never shrink past what the target's distance from the FOV edge allows, and don't trust speed/direction until the lock has settled (about 0.5 s)."))
        for gattr, gkey, gtitle in _AFOV_GROUPS:
            getattr(self, gattr).titleLabel.setText(t(gkey, gtitle))
        for attr, _g, kind, _f, key, title, desc, extra in _AFOV_CARDS:
            card = getattr(self, attr)
            card.titleLabel.setText(t(key, title))
            card.contentLabel.setText(t(key + "_desc", desc))
            if kind == 'combo':
                for i, (_v, ik, idef) in enumerate(extra):
                    card.combo.setItemText(i, t(ik, idef))
        for i, (key, default) in enumerate((("fov_mode_off", "Off"), ("fov_mode_fixed", "Fixed"), ("fov_mode_adaptive", "Adaptive"), ("fov_mode_dynamic", "Dynamic"), ("fov_mode_anchor", "Anchor"))):
            self.fovModeCombo.setItemText(i, t(key, default))
        for card, key, title, desc in (
            (self.fovRecoveryCard, "fov_recovery_duration", "FOV Recovery Duration", "How long the FOV takes to grow from its minimum back to full size (also the speed limit for Adaptive/Dynamic expansion). Controls HOW FAST it recovers. 0 = instant."),
            (self.stickyHintCard, "tracking_needs_sticky", "Needs Sticky Target Lock", "Keeping a lock outside the shrunk FOV needs Sticky Target Lock - turn it on under Target Tracking on the Aim page, where the other lock settings are too."),
        ):
            card.titleLabel.setText(t(key, title))
            card.contentLabel.setText(t(key + "_desc" if key != "tracking_needs_sticky" else "tracking_needs_sticky_desc", desc))
            _tip(card, card.contentLabel.text())

        self.detectIntervalCard.titleLabel.setText(t("detect_interval"))
        self.confidenceCard.titleLabel.setText(t("min_confidence"))
        self.semanticFilterCard.titleLabel.setText(t("semantic_filter_enabled", "Semantic FP Filter"))
        self.semanticFilterCard.contentLabel.setText(t("semantic_filter_desc", "Discard trees, vehicles, and HUD elements by class name and geometry"))
        self.detectModeCard.titleLabel.setText(t("detect_mode", "When Not Aiming"))
        for i, (key, default) in enumerate(zip(("detect_mode_full", "detect_mode_reduced", "detect_mode_stop"),
                                               _DETECT_MODE_LABELS)):
            self.detectModeCombo.setItemText(i, t(key, default))
        self._syncDetectModeCombo()
        self.singleTargetCard.titleLabel.setText(t("single_target_mode"))
        self.secondInferCard.titleLabel.setText(t("weapon_detection_method", "Weapon Detection Method"))
        self.secondInferCard.contentLabel.setText(t("weapon_detection_method_desc", "Off / OCR (PaddleOCR) / ONNX (HUD weapon detector)"))
        self.secondInferSegment.setItemText("off", t("weapon_detect_off", "Off"))
        self.secondInferSegment.setItemText("v1_ocr", t("weapon_detect_v1_ocr", "V1 OCR"))
        self.secondInferSegment.setItemText("v2_onnx", t("weapon_detect_v2_onnx", "V2 ONNX"))

