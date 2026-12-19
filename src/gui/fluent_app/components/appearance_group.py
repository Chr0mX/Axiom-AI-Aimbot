"""Window appearance settings: interface look, accent colour, animations, navigation dock, acrylic.

These are app-wide UI settings (not game-overlay drawing options), so they live on the Other page with
the language switch. Moved unchanged from the Visuals page; the group owns its cards, its signals and the
debounced acrylic refresh, and only needs the shared ``Config``."""
from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer
from qfluentwidgets import ComboBox, FluentIcon

from ..language_manager import t
from .accent_picker import AccentPicker
from .restart_countdown import RestartCountdown
from .slider_spin_card import SliderLabelCard
from .ui_kit import IS_GLASS, SettingCard, SettingCardGroup, SwitchSettingCard


class AppearanceGroup(SettingCardGroup):
    def __init__(self, parent=None):
        super().__init__(t("appearance_options", "Appearance"), parent)
        self._config = None
        self._acrylicRefreshTimer = QTimer(self)
        self._acrylicRefreshTimer.setSingleShot(True)
        self._acrylicRefreshTimer.setInterval(120)
        self._acrylicRefreshTimer.timeout.connect(self._refreshWindowEffect)
        self._build()
        self._connect()

    # ── construction ─────────────────────────────────────
    def _build(self):
        # Enable Acrylic
        self.enableAcrylicCard = SwitchSettingCard(
            FluentIcon.LAYOUT,
            t("enable_acrylic"),
            t("enable_acrylic_hint"),
            parent=self
        )

        # Acrylic Window Alpha
        self.windowAlphaCard = SliderLabelCard(
            FluentIcon.BRUSH,
            t("acrylic_window_alpha"),
            60, 255,
            format_func=lambda v: str(v),
            description="",
            slider_width=200,
            parent=self
        )

        # Interface look: Glass (default) / Classic. Chosen once at start-up, so a change restarts Axiom.
        self.uiStyleCard = SettingCard(
            FluentIcon.PALETTE,
            t("ui_style", "Interface Style"),
            t("ui_style_desc", "Glass is the current look; Classic is the earlier one. Changing it restarts Axiom."),
            self
        )
        self.uiStyleCombo = ComboBox()
        self.uiStyleCombo.addItems([t("ui_style_glass", "Glass"), t("ui_style_classic", "Classic")])
        self.uiStyleCombo.setMinimumWidth(110)
        self.uiStyleCard.hBoxLayout.addWidget(self.uiStyleCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.uiStyleCard.hBoxLayout.addSpacing(16)
        self._restarter = RestartCountdown(self, lambda: self._config)

        # Accent colour (sliders, switches, navigation capsule, buttons), animation switch, nav dock
        self.accentCard = SettingCard(
            FluentIcon.PALETTE,
            t("accent_color", "Accent Colour"),
            t("accent_color_desc", "Colour of sliders, switches, the navigation highlight and buttons"),
            self
        )
        self.accentPicker = AccentPicker(self.accentCard)
        self.accentCard.hBoxLayout.addWidget(self.accentPicker, 0, Qt.AlignmentFlag.AlignRight)
        self.accentCard.hBoxLayout.addSpacing(16)

        self.uiAnimationsCard = SwitchSettingCard(
            FluentIcon.SPEED_HIGH,
            t("ui_animations", "UI Animations"),
            t("ui_animations_desc", "Smooth page, switch and navigation transitions (off = instant)"),
            parent=self
        )

        self.navDockCard = SettingCard(
            FluentIcon.LAYOUT,
            t("nav_position", "Navigation Position"),
            t("nav_position_desc", "Dock the navigation bar at the top or as a rail on the left (you can also drag it)"),
            self
        )
        self.navDockCombo = ComboBox()
        self.navDockCombo.addItems([t("nav_position_top", "Top"), t("nav_position_left", "Left")])
        self.navDockCombo.setMinimumWidth(110)
        self.navDockCard.hBoxLayout.addWidget(self.navDockCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.navDockCard.hBoxLayout.addSpacing(16)

        self.addSettingCard(self.uiStyleCard)
        if IS_GLASS:
            self.addSettingCard(self.accentCard)
            self.addSettingCard(self.uiAnimationsCard)
            self.addSettingCard(self.navDockCard)
        else:
            # The classic look has no accent colour, animations or navigation dock: not shown at all.
            for _card in (self.accentCard, self.uiAnimationsCard, self.navDockCard):
                _card.setVisible(False)
        self.addSettingCard(self.enableAcrylicCard)
        self.addSettingCard(self.windowAlphaCard)

    def _connect(self):
        self.uiStyleCombo.currentIndexChanged.connect(self._onUiStyleChanged)
        self.accentPicker.colorChanged.connect(self._onAccentChanged)
        self.uiAnimationsCard.checkedChanged.connect(self._onUiAnimationsChanged)
        self.navDockCombo.currentIndexChanged.connect(self._onNavDockChanged)
        self.enableAcrylicCard.checkedChanged.connect(self._onAcrylicEnabledChanged)
        self.windowAlphaCard.valueChanged.connect(self._onWindowAlphaChanged)
        self.windowAlphaCard.slider.sliderReleased.connect(self._onWindowAlphaCommit)

    # ── config <-> widgets ───────────────────────────────
    def setConfig(self, config):
        self._config = config
        self.loadFromConfig()

    def loadFromConfig(self):
        """Silent: loading must never write back."""
        if not self._config:
            return
        self.uiStyleCombo.blockSignals(True)
        self.uiStyleCombo.setCurrentIndex(1 if getattr(self._config, 'ui_style', 'glass') == 'classic' else 0)
        self.uiStyleCombo.blockSignals(False)
        self.accentPicker.setColor(getattr(self._config, 'accent_color', '#7c6cf0'))
        self.uiAnimationsCard.blockSignals(True)
        self.uiAnimationsCard.setChecked(bool(getattr(self._config, 'ui_animations', True)))
        self.uiAnimationsCard.blockSignals(False)
        self.navDockCombo.blockSignals(True)
        self.navDockCombo.setCurrentIndex(1 if getattr(self._config, 'nav_dock', 'top') == 'left' else 0)
        self.navDockCombo.blockSignals(False)
        self.enableAcrylicCard.setChecked(self._config.enable_acrylic)
        safe_alpha = max(60, min(255, int(getattr(self._config, 'acrylic_window_alpha', 187))))
        if self._config.acrylic_window_alpha != safe_alpha:
            self._config.acrylic_window_alpha = safe_alpha
        self.windowAlphaCard.setValue(safe_alpha)
        self.updateVisibility()

    def updateVisibility(self):
        # Window transparency only exists with Acrylic on.
        self.windowAlphaCard.setVisible(bool(getattr(self._config, 'enable_acrylic', False)))

    # ── handlers (unchanged from the Visuals page) ───────
    def _onAccentChanged(self, hex_color):
        if not self._config:
            return
        win = self.window()
        if hasattr(win, 'setAccentColor'):
            win.setAccentColor(hex_color)          # stores it on the config too
        else:
            self._config.accent_color = hex_color

    def _onUiStyleChanged(self, index):
        """Save the chosen look and restart: the widget classes are bound once, at start-up."""
        if not self._config:
            return
        self._config.ui_style = 'classic' if index == 1 else 'glass'
        try:
            from core.config import save_config
            save_config(self._config)
        except Exception:      # noqa: BLE001 - the restart helper saves again
            pass
        self._restarter.start()

    def _onUiAnimationsChanged(self, checked):
        if not self._config:
            return
        win = self.window()
        if hasattr(win, 'setAnimationsEnabled'):
            win.setAnimationsEnabled(bool(checked))
        else:
            self._config.ui_animations = bool(checked)

    def _onNavDockChanged(self, index):
        if not self._config:
            return
        dock = 'left' if index == 1 else 'top'
        win = self.window()
        if hasattr(win, 'setNavDock'):
            win.setNavDock(dock)
        else:
            self._config.nav_dock = dock

    def _onAcrylicEnabledChanged(self, checked):
        if self._config:
            self._config.enable_acrylic = checked
            self.updateVisibility()
            self._refreshWindowEffect(apply_styles=True)

    def _onWindowAlphaChanged(self, value):
        if self._config:
            safe_alpha = max(60, min(255, int(value)))
            self._config.acrylic_window_alpha = safe_alpha
            self._scheduleAcrylicRefresh()

    def _onWindowAlphaCommit(self):
        self._refreshWindowEffect()

    def _scheduleAcrylicRefresh(self):
        if self._acrylicRefreshTimer.isActive():
            self._acrylicRefreshTimer.stop()
        self._acrylicRefreshTimer.start()

    def _refreshWindowEffect(self, apply_styles=False):
        """Notify window to refresh Acrylic effect and styles"""
        if self._acrylicRefreshTimer.isActive():
            self._acrylicRefreshTimer.stop()
        window = self.window()
        if window:
            if hasattr(window, '_applyAcrylicEffect'):
                window._applyAcrylicEffect()
            if apply_styles and hasattr(window, '_applyThemeStyles'):
                window._applyThemeStyles()

    # ── translations ─────────────────────────────────────
    def retranslate(self):
        self.titleLabel.setText(t("appearance_options"))
        self.uiStyleCard.titleLabel.setText(t("ui_style", "Interface Style"))
        self.uiStyleCard.contentLabel.setText(t("ui_style_desc", "Glass is the current look; Classic is the earlier one. Changing it restarts Axiom."))
        self.uiStyleCombo.blockSignals(True)
        self.uiStyleCombo.setItemText(0, t("ui_style_glass", "Glass"))
        self.uiStyleCombo.setItemText(1, t("ui_style_classic", "Classic"))
        self.uiStyleCombo.blockSignals(False)
        self.accentCard.titleLabel.setText(t("accent_color", "Accent Colour"))
        self.accentCard.contentLabel.setText(t("accent_color_desc", "Colour of sliders, switches, the navigation highlight and buttons"))
        self.uiAnimationsCard.titleLabel.setText(t("ui_animations", "UI Animations"))
        self.uiAnimationsCard.contentLabel.setText(t("ui_animations_desc", "Smooth page, switch and navigation transitions (off = instant)"))
        self.navDockCard.titleLabel.setText(t("nav_position", "Navigation Position"))
        self.navDockCard.contentLabel.setText(t("nav_position_desc", "Dock the navigation bar at the top or as a rail on the left (you can also drag it)"))
        self.navDockCombo.blockSignals(True)
        self.navDockCombo.setItemText(0, t("nav_position_top", "Top"))
        self.navDockCombo.setItemText(1, t("nav_position_left", "Left"))
        self.navDockCombo.blockSignals(False)
        self.enableAcrylicCard.titleLabel.setText(t("enable_acrylic"))
        self.enableAcrylicCard.contentLabel.setText(t("enable_acrylic_hint"))
        self.windowAlphaCard.titleLabel.setText(t("acrylic_window_alpha"))
        self.windowAlphaCard.contentLabel.setText("")
