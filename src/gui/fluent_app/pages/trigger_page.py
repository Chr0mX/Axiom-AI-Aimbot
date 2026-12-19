# trigger_page.py
"""自動扳機頁面 - 自動射擊設定"""

from PyQt6.QtCore import Qt
from qfluentwidgets import (
    FluentIcon, ComboBox
)
from ..components.ui_kit import SettingCard, SwitchSettingCard, SettingCardGroup
from ..components.slider_spin_card import SliderDoubleSpinCard

from ..base_page import BasePage
from ..components.combo_utils import reset_items
from ..language_manager import t

# Single Target Mode only narrows what auto-fire and the capture preview see; aiming is unchanged.
_SINGLE_TARGET_DESC = ("Auto-fire and the capture preview only use the target the aim picked. "
                       "Aiming and the overlay are not affected.")

# Click backends the auto-fire can use (same list as the Web Control Trigger tab; the Aim page
# sets makcu / vigem_network together with the Move Method via core.aim_coupling).
_CLICK_METHODS = ("mouse_event", "sendinput", "ddxoft", "arduino", "makcu", "xbox", "vigem_network")


class TriggerPage(BasePage):
    """自動扳機頁面"""

    def __init__(self, parent=None):
        super().__init__("tab_auto_features", parent)
        self._config = None
        self._initWidgets()
        self._initLayout()
        self._connectSignals()

    def setConfig(self, config):
        """設定 Config 實例並載入值"""
        self._config = config
        self._loadFromConfig()

    def _initWidgets(self):
        """初始化所有控制項"""

        # === 自動射擊設定 ===
        self.fireGroup = SettingCardGroup(t("auto_fire_group", "Auto-Fire"), self.scrollWidget)

        # 自動射擊目標
        self.fireTargetCombo = ComboBox()
        self.fireTargetCombo.addItems([t("head"), t("body"), t("both")])
        self.fireTargetCombo.setMinimumWidth(120)
        self.fireTargetCard = SettingCard(
            FluentIcon.PEOPLE,
            t("auto_fire_target"),
            t("auto_fire_target_desc", "Which part of a target the crosshair must be on before it fires"),
            self.fireGroup
        )
        self.fireTargetCard.hBoxLayout.addWidget(self.fireTargetCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.fireTargetCard.hBoxLayout.addSpacing(16)

        # 持續自動射擊（不需按住按鍵）
        self.alwaysAutoFireCard = SwitchSettingCard(
            FluentIcon.RINGER,
            t("always_auto_fire"),
            t("always_auto_fire_desc", "Fire whenever the crosshair is on a target, without holding a key"),
            parent=self.fireGroup
        )

        # 滑鼠點擊方式（自動射擊使用的模擬信號）
        self.mouseClickCombo = ComboBox()
        self.mouseClickCombo.addItems(list(_CLICK_METHODS))
        self.mouseClickCombo.setMinimumWidth(150)
        self.mouseClickCard = SettingCard(
            FluentIcon.FINGERPRINT,
            t("mouse_click_method"),
            t("mouse_click_method_desc", "How the auto-fire click is sent. Setting the Move Method to MAKCU or ViGEm Network switches it to match"),
            self.fireGroup
        )
        self.mouseClickCard.hBoxLayout.addWidget(self.mouseClickCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.mouseClickCard.hBoxLayout.addSpacing(16)

        # 開鏡延遲 - 使用 SliderDoubleSpinCard
        self.scopeDelayCard = SliderDoubleSpinCard(
            FluentIcon.HISTORY,
            t("scope_delay"),
            0.0, 2.0,
            decimals=2,
            step=0.01,
            suffix="s",
            description=t("scope_delay_desc", "Wait this long after the fire key is pressed before the first shot"),
            parent=self.fireGroup
        )

        # 射擊間隔 - 使用 SliderDoubleSpinCard
        self.fireIntervalCard = SliderDoubleSpinCard(
            FluentIcon.SPEED_HIGH,
            t("fire_interval"),
            0.01, 1.0,
            decimals=2,
            step=0.01,
            suffix="s",
            description=t("fire_interval_desc", "Shortest time between two shots"),
            parent=self.fireGroup
        )

    def _initLayout(self):
        """排版所有控制項"""
        # 自動射擊設定
        self.fireGroup.addSettingCard(self.fireTargetCard)
        self.fireGroup.addSettingCard(self.alwaysAutoFireCard)
        self.fireGroup.addSettingCard(self.mouseClickCard)
        self.fireGroup.addSettingCard(self.scopeDelayCard)
        self.fireGroup.addSettingCard(self.fireIntervalCard)
        self.singleTargetCard = SwitchSettingCard(
            FluentIcon.PEOPLE,
            t("single_target_mode"),
            t("single_target_mode_desc", _SINGLE_TARGET_DESC),
            parent=self.fireGroup,
        )
        self.sprayCard = SwitchSettingCard(
            FluentIcon.RINGER,
            t("auto_fire_spray", "Spray"),
            t("auto_fire_spray_desc", "Hold fire while the crosshair is on target, and release when it leaves"),
            parent=self.fireGroup,
        )
        self.fireGroup.addSettingCard(self.sprayCard)
        self.fireGroup.addSettingCard(self.singleTargetCard)
        self.addContent(self.fireGroup)

        self.scrollLayout.addStretch(1)

    def _connectSignals(self):
        """連接信號"""
        # 自動射擊設定
        self.fireTargetCombo.currentIndexChanged.connect(self._onFireTargetChanged)
        self.alwaysAutoFireCard.checkedChanged.connect(self._onAlwaysAutoFireChanged)
        self.mouseClickCombo.currentTextChanged.connect(self._onMouseClickChanged)
        self.scopeDelayCard.valueChanged.connect(self._onScopeDelayChanged)
        self.fireIntervalCard.valueChanged.connect(self._onFireIntervalChanged)
        self.sprayCard.checkedChanged.connect(self._onSprayChanged)
        self.singleTargetCard.checkedChanged.connect(self._onSingleTargetChanged)

    def _loadFromConfig(self):
        """從 Config 載入值"""
        if not self._config:
            return

        # 自動射擊設定
        targets = ["head", "body", "both"]
        if self._config.auto_fire_target_part in targets:
            self.fireTargetCombo.setCurrentIndex(targets.index(self._config.auto_fire_target_part))
        self.alwaysAutoFireCard.setChecked(getattr(self._config, 'always_auto_fire', False))
        self.sprayCard.setChecked(bool(getattr(self._config, 'auto_fire_spray', False)))
        self.singleTargetCard.setChecked(bool(getattr(self._config, 'single_target_mode', False)))

        # 滑鼠點擊方式
        current_click = getattr(self._config, 'mouse_click_method', 'mouse_event')
        if current_click in _CLICK_METHODS:
            self.mouseClickCombo.blockSignals(True)
            self.mouseClickCombo.setCurrentIndex(_CLICK_METHODS.index(current_click))
            self.mouseClickCombo.blockSignals(False)

        # 開鏡延遲 - 使用新組件的 setValue
        self.scopeDelayCard.setValue(self._config.auto_fire_delay)

        # 射擊間隔 - 使用新組件的 setValue
        self.fireIntervalCard.setValue(self._config.auto_fire_interval)

    # === 回調函數 ===
    def _onFireTargetChanged(self, index):
        if self._config:
            targets = ["head", "body", "both"]
            self._config.auto_fire_target_part = targets[index]

    def _onScopeDelayChanged(self, value):
        """開鏡延遲改變"""
        if self._config:
            self._config.auto_fire_delay = value

    def _onAlwaysAutoFireChanged(self, checked):
        if self._config:
            self._config.always_auto_fire = checked
            # ai_loop already ignores the reduced detection rate while this is on, so the saved
            # "When Not Aiming" choice is left alone (it used to be overwritten and never restored).

    def _onMouseClickChanged(self, text):
        if self._config:
            self._config.mouse_click_method = text
            if text == "ddxoft":
                try:
                    from win_utils import ensure_ddxoft_ready
                    ensure_ddxoft_ready()
                except ImportError:
                    pass

    def _onFireIntervalChanged(self, value):
        """射擊間隔改變"""
        if self._config:
            self._config.auto_fire_interval = value

    def _onSingleTargetChanged(self, checked):
        if self._config:
            self._config.single_target_mode = bool(checked)

    def _onSprayChanged(self, checked):
        if self._config:
            self._config.auto_fire_spray = bool(checked)

    def retranslateUi(self):
        """刷新翻譯"""
        super().retranslateUi()

        # 群組標題
        self.fireGroup.titleLabel.setText(t("auto_fire_group", "Auto-Fire"))

        # 自動射擊設定
        self.fireTargetCard.titleLabel.setText(t("auto_fire_target"))
        self.fireTargetCard.contentLabel.setText(t("auto_fire_target_desc", "Which part of a target the crosshair must be on before it fires"))
        self.alwaysAutoFireCard.titleLabel.setText(t("always_auto_fire"))
        self.alwaysAutoFireCard.contentLabel.setText(t("always_auto_fire_desc", "Fire whenever the crosshair is on a target, without holding a key"))
        self.mouseClickCard.titleLabel.setText(t("mouse_click_method"))
        self.mouseClickCard.contentLabel.setText(t("mouse_click_method_desc", "How the auto-fire click is sent. Setting the Move Method to MAKCU or ViGEm Network switches it to match"))
        self.scopeDelayCard.titleLabel.setText(t("scope_delay"))
        self.scopeDelayCard.contentLabel.setText(t("scope_delay_desc", "Wait this long after the fire key is pressed before the first shot"))
        self.fireIntervalCard.titleLabel.setText(t("fire_interval"))
        self.fireIntervalCard.contentLabel.setText(t("fire_interval_desc", "Shortest time between two shots"))
        self.sprayCard.titleLabel.setText(t("auto_fire_spray", "Spray"))
        self.sprayCard.contentLabel.setText(t("auto_fire_spray_desc", "Hold fire while the crosshair is on target, and release when it leaves"))
        self.singleTargetCard.titleLabel.setText(t("single_target_mode"))
        self.singleTargetCard.contentLabel.setText(t("single_target_mode_desc", _SINGLE_TARGET_DESC))

        # 更新 ComboBox 內容
        reset_items(self.fireTargetCombo, [t("head"), t("body"), t("both")])

