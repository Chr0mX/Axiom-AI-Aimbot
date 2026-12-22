"""Visual Debug settings (Visuals page): optional, read-only overlays for inspecting coordinates, state,
transforms and timing. Everything is off by default; the options only show while the master switch is on.

The overlays themselves are built by ``core/visual_debug.py`` and drawn by the in-game overlay, the UVC/NDI/UDP
preview and the Web ESP page. This group only edits the ``debug_*`` fields of the shared ``Config`` and offers
the one-click snapshot dump.
"""
from __future__ import annotations

from qfluentwidgets import FluentIcon, PushButton

from core import debug_layout, visual_debug
from ..language_manager import t
from .notify import notify
from .slider_spin_card import SliderLabelCard
from .ui_kit import SettingCard, SettingCardGroup, SwitchSettingCard
from PyQt6.QtCore import Qt

# (attribute, i18n key, English title, English description) — one switch each, in the order they are listed.
_OPTIONS = (
    ("debug_guides", "debug_guides", "Reference Guides",
     "Cyan: raw pixel guides (view bounds, centre, ticks). Orange dashed: the transformed crosshair, detection "
     "region and configured FOV. If the two disagree, a transform is wrong."),
    ("debug_readout", "debug_readout", "Coordinate Readout",
     "Screen / window / DPI / capture size and offsets, with a warning when the overlay and the config disagree, "
     "and the live MAKCU connection path."),
    ("debug_raw_vs_final", "debug_raw_vs_final", "Raw vs Final Geometry",
     "Magenta dotted: the raw detector box and aim point. Yellow lines: raw to drawn and raw to predicted. Red: "
     "clipped or off-screen boxes."),
    ("debug_labels", "debug_labels", "Element Labels",
     "Per box: id, confidence, data age, visible / enabled / clipped / stale flags and why a box was skipped."),
    ("debug_timing", "debug_timing", "Timing HUD",
     "Render FPS, frame time (avg / p95 / max), data rate vs render rate, stale / dropped counters and queue depth."),
    ("debug_legend", "debug_legend", "Legend",
     "Colour key with the live thresholds behind it (min confidence, FOV, stale limits, opacity)."),
)


class VisualDebugGroup(SettingCardGroup):
    def __init__(self, parent=None):
        super().__init__(t("visual_debug_group", "Visual Debug"), parent)
        self._config = None
        self._loading = False
        self.masterCard = SwitchSettingCard(
            FluentIcon.DEVELOPER_TOOLS,
            t("debug_visuals_enabled", "Visual Debug"),
            t("debug_visuals_enabled_hint",
              "Master switch for the debug overlays below. Read-only: they never change what is detected, "
              "selected or sent to a device. Off = nothing is built or drawn."),
            parent=self)
        self.optionCards = {}
        for attr, key, title, desc in _OPTIONS:
            self.optionCards[attr] = SwitchSettingCard(FluentIcon.VIEW, t(key, title), t(key + "_hint", desc), parent=self)
        self.opacityCard = SliderLabelCard(
            FluentIcon.BRUSH, t("debug_opacity", "Debug Opacity"), 20, 100,
            format_func=lambda v: "%d%%" % v, description="", slider_width=200, parent=self)
        self.snapshotBtn = PushButton(t("debug_snapshot_btn", "Save Snapshot"))
        self.snapshotCard = SettingCard(
            FluentIcon.SAVE, t("debug_snapshot", "Debug Snapshot"),
            t("debug_snapshot_hint",
              "Write one frame of config, viewport / DPI, raw inputs, transformed coordinates and filter decisions "
              "to user/debug_snapshots/ as JSON."), self)
        self.snapshotCard.hBoxLayout.addWidget(self.snapshotBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.snapshotCard.hBoxLayout.addSpacing(16)

        # The four text panels (readout / timing / filters / legend) can be moved: a miniature editor, since the
        # in-game overlay itself is click-through.
        self.layoutBtn = PushButton(t("debug_layout_btn", "Move Panels…"))
        self.layoutResetBtn = PushButton(t("debug_layout_reset_btn", "Reset"))
        self.layoutCard = SettingCard(
            FluentIcon.MOVE, t("debug_layout_card", "Panel Positions"),
            t("debug_layout_card_hint",
              "Drag the Readout, Timing, Filters and Legend panels anywhere on screen. The overlay, the preview and "
              "the Web ESP page all follow."), self)
        self.layoutCard.hBoxLayout.addWidget(self.layoutBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.layoutCard.hBoxLayout.addSpacing(8)
        self.layoutCard.hBoxLayout.addWidget(self.layoutResetBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.layoutCard.hBoxLayout.addSpacing(16)
        self._layoutDialog = None

        self.addSettingCard(self.masterCard)
        for card in self.optionCards.values():
            self.addSettingCard(card)
        self.addSettingCard(self.opacityCard)
        self.addSettingCard(self.layoutCard)
        self.addSettingCard(self.snapshotCard)

        self.masterCard.checkedChanged.connect(self._onMaster)
        for attr, card in self.optionCards.items():
            card.checkedChanged.connect(lambda checked, a=attr: self._onOption(a, checked))
        self.opacityCard.valueChanged.connect(self._onOpacity)
        self.snapshotBtn.clicked.connect(self._onSnapshot)
        self.layoutBtn.clicked.connect(self._onMovePanels)
        self.layoutResetBtn.clicked.connect(self._onResetPanels)

    # ── config <-> widgets ───────────────────────────────────
    def setConfig(self, config) -> None:
        self._config = config
        self.refreshFromConfig()

    def refreshFromConfig(self) -> None:
        c = self._config
        if c is None:
            return
        if self._layoutDialog is not None and self._layoutDialog.isVisible():
            self._layoutDialog.refresh()
        self._loading = True
        try:
            self.masterCard.setChecked(bool(getattr(c, "debug_visuals_enabled", False)))
            for attr, card in self.optionCards.items():
                card.setChecked(bool(getattr(c, attr, False)))
            self.opacityCard.setValue(int(getattr(c, "debug_opacity", 70) or 70))
        finally:
            self._loading = False
        self._updateVisibility()

    def _updateVisibility(self) -> None:
        """The options only exist while the master switch is on (hidden, never greyed out)."""
        on = bool(self._config and getattr(self._config, "debug_visuals_enabled", False))
        for card in self.optionCards.values():
            card.setVisible(on)
        self.opacityCard.setVisible(on)
        self.layoutCard.setVisible(on)
        self.snapshotCard.setVisible(on)

    # ── handlers ─────────────────────────────────────────────
    def _onMaster(self, checked: bool) -> None:
        if self._config is not None and not self._loading:
            self._config.debug_visuals_enabled = bool(checked)
        self._updateVisibility()

    def _onOption(self, attr: str, checked: bool) -> None:
        if self._config is not None and not self._loading:
            setattr(self._config, attr, bool(checked))

    def _onOpacity(self, value: int) -> None:
        if self._config is not None and not self._loading:
            self._config.debug_opacity = max(20, min(100, int(value)))

    def _onMovePanels(self) -> None:
        if self._config is None:
            return
        from .debug_layout_dialog import DebugLayoutDialog
        dlg = self._layoutDialog
        if dlg is None:
            dlg = self._layoutDialog = DebugLayoutDialog(self._config, self.window())
        dlg.refresh()
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _onResetPanels(self) -> None:
        if self._config is None:
            return
        self._config.debug_panel_positions = debug_layout.reset(getattr(self._config, "debug_panel_positions", None))
        if self._layoutDialog is not None:
            self._layoutDialog.refresh()

    def _onSnapshot(self) -> None:
        if self._config is None:
            return
        try:
            path = visual_debug.save_snapshot(self._config)
        except Exception as exc:     # noqa: BLE001 - tell the user instead of a silent button
            notify(self.window(), "error", t("debug_snapshot_failed", "Could not save the snapshot"), str(exc))
            return
        notify(self.window(), "success", t("debug_snapshot_saved", "Debug snapshot saved"), path)

    def retranslateUi(self) -> None:
        self.titleLabel.setText(t("visual_debug_group", "Visual Debug"))
        self.masterCard.titleLabel.setText(t("debug_visuals_enabled", "Visual Debug"))
        self.masterCard.contentLabel.setText(t(
            "debug_visuals_enabled_hint",
            "Master switch for the debug overlays below. Read-only: they never change what is detected, "
            "selected or sent to a device. Off = nothing is built or drawn."))
        for attr, key, title, desc in _OPTIONS:
            card = self.optionCards[attr]
            card.titleLabel.setText(t(key, title))
            card.contentLabel.setText(t(key + "_hint", desc))
        self.opacityCard.titleLabel.setText(t("debug_opacity", "Debug Opacity"))
        self.layoutCard.titleLabel.setText(t("debug_layout_card", "Panel Positions"))
        self.layoutCard.contentLabel.setText(t(
            "debug_layout_card_hint",
            "Drag the Readout, Timing, Filters and Legend panels anywhere on screen. The overlay, the preview and "
            "the Web ESP page all follow."))
        self.layoutBtn.setText(t("debug_layout_btn", "Move Panels…"))
        self.layoutResetBtn.setText(t("debug_layout_reset_btn", "Reset"))
        self.snapshotCard.titleLabel.setText(t("debug_snapshot", "Debug Snapshot"))
        self.snapshotCard.contentLabel.setText(t(
            "debug_snapshot_hint",
            "Write one frame of config, viewport / DPI, raw inputs, transformed coordinates and filter decisions "
            "to user/debug_snapshots/ as JSON."))
        self.snapshotBtn.setText(t("debug_snapshot_btn", "Save Snapshot"))
