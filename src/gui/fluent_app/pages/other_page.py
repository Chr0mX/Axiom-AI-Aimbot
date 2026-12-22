# other_page.py
"""其他設定頁面 - 關於資訊"""

import logging
import os
import sys
from PyQt6.QtCore import Qt, QUrl, QTimer
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QApplication, QFileDialog, QMessageBox
from PyQt6.QtGui import QDesktopServices, QIcon
from qfluentwidgets import (
    FluentIcon, PrimaryPushButton,
    PushButton, BodyLabel, ComboBox, SubtitleLabel, CaptionLabel, isDarkTheme
)
from ..components.ui_kit import SettingCard, SwitchSettingCard, SettingCardGroup
from ..components.appearance_group import AppearanceGroup
from ..components.workers import run_in_worker

from ..base_page import BasePage
from core.paths import src_dir
from ..language_manager import t
from ..theme_colors import ThemeColors
from ..components.no_wheel_widgets import NoWheelSpinBox
from win_utils.makcu_mouse import makcu_mouse as _makcu_mouse, is_makcu_connected
from version import __version__

logger = logging.getLogger(__name__)

_RECOIL_IMPORT_DESC = ("Imports per-weapon recoil patterns (auto and burst weapons) from a trajectory JSON file into "
                       "user/weapon_profiles.json. Then set Recoil Scale on the Aim page.")
_ATTACH_DESC = ("Names the attachments in the weapon HUD boxes (OCR) from your own icon pack. "
                "Built once on this PC from the pack's .zip; nothing is uploaded.")


class OtherPage(BasePage):
    """其他設定頁面"""
    
    def __init__(self, parent=None):
        super().__init__("tab_program_control", parent)
        self._config = None
        self._makcuInfoBusy = False
        # Debounces a Web Control server restart after a port-field edit —
        # same reasoning as visuals_page.py's Web ESP restart timer: a
        # restart is a real socket rebind, not a cheap config write.
        self._webControlRestartTimer = QTimer(self)
        self._webControlRestartTimer.setSingleShot(True)
        self._webControlRestartTimer.setInterval(600)
        self._webControlRestartTimer.timeout.connect(self._restartWebControlIfRunning)
        self._initWidgets()
        self._initLayout()
        self._connectSignals()
        self._markAdvancedCards()
        self.addAdvancedSwitch()
    
    def setConfig(self, config):
        """設定 Config 實例並載入值"""
        self._config = config
        self._loadFromConfig()
    
    def _initWidgets(self):
        """初始化所有控制項"""

        # === Application Settings ===
        self.appSettingsGroup = SettingCardGroup(t("app_settings", "Application"), self.scrollWidget)

        self.languageBtn = PushButton(t("change_language", "Change Language"))
        self.languageBtn.setIcon(FluentIcon.LANGUAGE)
        self.languageCard = SettingCard(
            FluentIcon.LANGUAGE,
            t("language_settings", "Language"),
            "",
            self.appSettingsGroup
        )
        self.languageCard.hBoxLayout.addWidget(self.languageBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.languageCard.hBoxLayout.addSpacing(16)

        # === Performance ===
        # Interface look, accent, animations, navigation dock, acrylic (moved here from the Visuals page).
        self.appearanceGroup = AppearanceGroup(self.scrollWidget)
        self.windowAlphaCard = self.appearanceGroup.windowAlphaCard      # advanced card, registered below

        self.perfGroup = SettingCardGroup(t("performance_settings", "Performance"), self.scrollWidget)

        self.threadPriorityCombo = ComboBox()
        self.threadPriorityCombo.addItems(["Normal", "Above Normal", "High", "Time Critical"])
        self.threadPriorityCombo.setMinimumWidth(150)
        self.threadPriorityCard = SettingCard(
            FluentIcon.SPEED_HIGH,
            t("thread_priority", "Thread Priority"),
            t("thread_priority_desc", "CPU priority for inference, capture and preprocess threads. Takes effect on next inference start."),
            self.perfGroup
        )
        self.threadPriorityCard.hBoxLayout.addWidget(self.threadPriorityCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.threadPriorityCard.hBoxLayout.addSpacing(16)

        # GIL switch interval (core/perf_tuning.py): applied live; the same as launching with AXIOM_SWITCH_INTERVAL_MS.
        self.switchIntervalCombo = ComboBox()
        self.switchIntervalCombo.addItems(self._switchIntervalLabels())
        self.switchIntervalCombo.setMinimumWidth(150)
        self.switchIntervalCard = SettingCard(
            FluentIcon.SPEED_OFF,
            t("switch_interval", "GIL Switch Interval"),
            t("switch_interval_desc", "How long a Python thread may hold the GIL before another can take over. Shorter can smooth out latency spikes (compare Pipeline Timing p99). Applies immediately."),
            self.perfGroup
        )
        self.switchIntervalCard.hBoxLayout.addWidget(self.switchIntervalCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.switchIntervalCard.hBoxLayout.addSpacing(16)

        # GPU preprocessing (core/gpu_preprocess.py): CUDA / TensorRT only, automatic CPU fallback.
        self.gpuPreprocessCard = SwitchSettingCard(
            FluentIcon.SPEED_HIGH,
            t("gpu_preprocess", "GPU Preprocessing"),
            t("gpu_preprocess_desc", "Colour swap, scaling and upload of each frame on the GPU instead of the CPU (CUDA / TensorRT only, falls back automatically). Compare the Preprocess row in Pipeline Timing."),
            parent=self.perfGroup
        )

        # Pipeline timing (core/pipeline_stats.py): live per-stage numbers + a copyable report to share.
        self.pipelineCard = SettingCard(
            FluentIcon.SPEED_HIGH,
            t("pipeline_timing", "Pipeline Timing"),
            t("pipeline_timing_desc", "Where each frame's time goes while detection runs."),
            self.perfGroup
        )
        self.pipelineCopyBtn = PushButton(t("pipeline_copy", "Copy report"))
        self.pipelineCard.hBoxLayout.addWidget(self.pipelineCopyBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.pipelineCard.hBoxLayout.addSpacing(16)
        self.pipelineCopyBtn.clicked.connect(self._onCopyPipelineReport)
        self._pipelineTimer = QTimer(self)
        self._pipelineTimer.timeout.connect(self._refreshPipelineText)
        self._pipelineTimer.start(1000)

        # === Attachment Icons (core/attachment_icon_builder.py) ===
        # One click: pick the user's own icon pack (.zip) and build user/attachment_icons/ with Qt's SVG
        # renderer, so OCR1 can name the attachments in the HUD boxes. No terminal, no cairosvg.
        self.attachGroup = SettingCardGroup(t("attach_icons_group", "Weapon HUD"), self.scrollWidget)
        self.attachIconsCard = SettingCard(
            FluentIcon.PHOTO,
            t("attach_icons_title", "Attachment Icons"),
            t("attach_icons_desc", _ATTACH_DESC),      # non-empty: an empty card hides its content label for good
            self.attachGroup
        )
        self.attachIconsBtn = PushButton("")
        self.attachIconsCard.hBoxLayout.addWidget(self.attachIconsBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.attachIconsCard.hBoxLayout.addSpacing(16)
        self._refreshAttachmentIconsText()

        # === Recoil Patterns (core/recoil_import.py) ===
        # Import auto/burst trajectory data from a JSON file into user/weapon_profiles.json.
        self.recoilImportCard = SettingCard(
            FluentIcon.DOWN,
            t("recoil_import_title", "Recoil Patterns"),
            t("recoil_import_desc", _RECOIL_IMPORT_DESC),
            self.attachGroup
        )
        self.recoilImportBtn = PushButton(t("recoil_import_btn", "Import from JSON…"))
        self.recoilImportCard.hBoxLayout.addWidget(self.recoilImportBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.recoilImportCard.hBoxLayout.addSpacing(16)
        self._refreshRecoilImportText()

        # === Console window and Exit & Save: part of the Application group (the page is already "Other") ===

        # 顯示終端視窗
        self.showConsoleCard = SwitchSettingCard(
            FluentIcon.COMMAND_PROMPT,
            t("show_console"),
            t("show_console_desc", "Log window. The app keeps running while text in this window is selected."),
            parent=self.appSettingsGroup
        )

        # Log files: the console window is hidden by default, so the log and the crash report are how a problem
        # gets diagnosed (core/crash_handlers.py writes both to user/logs/).
        self.openLogBtn = PushButton(t("open_log_folder_btn", "Open"))
        self.openLogCard = SettingCard(
            FluentIcon.FOLDER,
            t("open_log_folder", "Log Files"),
            t("open_log_folder_desc", "Where Axiom writes its log (axiom.log) and, after a crash, crash.log. Attach them when reporting a problem."),
            self.appSettingsGroup
        )
        self.openLogCard.hBoxLayout.addWidget(self.openLogBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.openLogCard.hBoxLayout.addSpacing(16)

        # 離開並儲存
        self.exitSaveBtn = PrimaryPushButton(t("exit_and_save").replace("&", "&&"))
        self.exitSaveCard = SettingCard(
            FluentIcon.POWER_BUTTON,
            t("exit_and_save"),
            "",
            self.appSettingsGroup
        )
        self.exitSaveCard.hBoxLayout.addWidget(self.exitSaveBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.exitSaveCard.hBoxLayout.addSpacing(16)

        # === Remote Control (Web Control API) ===
        # A control-plane LAN API — lets a browser on another PC call the
        # same main-function actions the Qt GUI does (see
        # core/app_controller.py). Sibling feature to the Web ESP overlay
        # above; kept in its own group since it's a different concern
        # (control, not just viewing) with its own auth token.
        self.webControlGroup = SettingCardGroup(t("web_control_settings", "Remote Control"), self.scrollWidget)

        self.webControlEnableCard = SwitchSettingCard(
            FluentIcon.GLOBE,
            t("web_control_enabled", "Enable Web Control"),
            t("web_control_desc", "Let a browser on your LAN control main functions (always-aim, status) over a token-authenticated API."),
            parent=self.webControlGroup
        )

        self.webControlPortSpin = NoWheelSpinBox()
        self.webControlPortSpin.setRange(1024, 65535)
        self.webControlPortCard = SettingCard(
            FluentIcon.WIFI,
            t("web_control_port", "Port"),
            t("web_control_port_desc", "Port the control API listens on."),
            self.webControlGroup
        )
        self.webControlPortCard.hBoxLayout.addWidget(self.webControlPortSpin, 0, Qt.AlignmentFlag.AlignRight)
        self.webControlPortCard.hBoxLayout.addSpacing(16)

        self.webControlCopyTokenBtn = PushButton(t("web_control_copy", "Copy"))
        self.webControlCopyTokenBtn.setIcon(FluentIcon.COPY)
        self.webControlRegenTokenBtn = PushButton(t("web_control_regenerate", "Regenerate"))
        self.webControlRegenTokenBtn.setIcon(FluentIcon.SYNC)
        self.webControlTokenCard = SettingCard(
            FluentIcon.CERTIFICATE,
            t("web_control_token", "Access Token"),
            t("web_control_token_desc", "Paste this into the web client so it's allowed to send commands."),
            self.webControlGroup,
        )
        self.webControlTokenCard.hBoxLayout.addWidget(self.webControlCopyTokenBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.webControlTokenCard.hBoxLayout.addSpacing(8)
        self.webControlTokenCard.hBoxLayout.addWidget(self.webControlRegenTokenBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.webControlTokenCard.hBoxLayout.addSpacing(16)

        self.webControlOpenBtn = PushButton(t("web_control_open", "Open in browser"))
        self.webControlConnectCard = SettingCard(
            FluentIcon.LINK,
            t("web_control_connect", "Connect"),
            t("web_control_connect_desc", "Open this URL on the same PC, or on any device on your LAN."),
            self.webControlGroup,
        )
        self.webControlConnectCard.hBoxLayout.addWidget(self.webControlOpenBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.webControlConnectCard.hBoxLayout.addSpacing(16)

        # === Environment — TensorRT ===
        self.trtGroup = SettingCardGroup(t("env_trt", "TensorRT"), self.scrollWidget)

        self.trtRecheckBtn = PushButton(t("trt_recheck", "Re-check"))
        self.trtRecheckBtn.setIcon(FluentIcon.SYNC)
        self.trtStatusCard = SettingCard(
            FluentIcon.IOT,
            t("trt_status", "TensorRT Status"),
            t("trt_checking", "Checking…"),
            self.trtGroup,
        )
        self.trtStatusCard.hBoxLayout.addWidget(self.trtRecheckBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.trtStatusCard.hBoxLayout.addSpacing(16)

        self.trtVersionCard = SettingCard(
            FluentIcon.INFO,
            t("trt_version", "TensorRT Version"),
            "—",
            self.trtGroup,
        )

        self.trtLibsCard = SettingCard(
            FluentIcon.FOLDER,
            t("trt_libs_path", "TensorRT DLL Path"),
            "—",
            self.trtGroup,
        )

        self.trtCacheCard = SettingCard(
            FluentIcon.FOLDER,
            t("trt_cache_path", "Engine Cache Path"),
            "—",
            self.trtGroup,
        )

        self.trtAppdataCard = SettingCard(
            FluentIcon.FOLDER,
            "AppData Packages Path",
            "—",
            self.trtGroup,
        )

        # === Environment — DirectML ===
        self.dmlGroup = SettingCardGroup(t("env_dml", "DirectML"), self.scrollWidget)

        self.dmlStatusCard = SettingCard(
            FluentIcon.IOT,
            t("dml_status", "DirectML Status"),
            t("dml_checking", "Checking…"),
            self.dmlGroup,
        )

        self.dmlDllCard = SettingCard(
            FluentIcon.FOLDER,
            t("dml_dll_path", "DirectML DLL Path"),
            "—",
            self.dmlGroup,
        )

        self.dmlEmbeddedPathCard = SettingCard(
            FluentIcon.FOLDER,
            t("dml_embedded_path", "Embedded ORT-DirectML Path"),
            "—",
            self.dmlGroup,
        )

        # === MAKCU Hardware ===
        self.makcuHwGroup = SettingCardGroup(t("makcu_hw_info", "MAKCU Hardware"), self.scrollWidget)

        self.makcuHwStatusCard = SettingCard(
            FluentIcon.IOT, t("makcu_hw_status", "Status"), "—", self.makcuHwGroup)

        self.makcuHwPortCard   = SettingCard(FluentIcon.WIFI,            t("makcu_hw_port",   "COM Port"),     "—", self.makcuHwGroup)
        self.makcuHwBaudCard   = SettingCard(FluentIcon.SPEED_HIGH,      t("makcu_hw_baud",   "Baud Rate"),    "—", self.makcuHwGroup)
        self.makcuHwVerCard    = SettingCard(FluentIcon.TAG,             t("makcu_hw_ver",    "Version"),      "—", self.makcuHwGroup)
        self.makcuHwModelCard  = SettingCard(FluentIcon.DEVELOPER_TOOLS, t("makcu_hw_model",  "Model"),        "—", self.makcuHwGroup)
        self.makcuHwVendorCard = SettingCard(FluentIcon.GLOBE,           t("makcu_hw_vendor", "Vendor"),       "—", self.makcuHwGroup)
        self.makcuHwTempCard   = SettingCard(FluentIcon.CALORIES,        t("makcu_hw_temp",   "Temperature"),  "—", self.makcuHwGroup)
        _grey = f"color: {ThemeColors.TEXT_TERTIARY.get()};"
        for _card in (self.makcuHwVerCard, self.makcuHwModelCard,
                      self.makcuHwVendorCard, self.makcuHwTempCard):
            _card.contentLabel.setStyleSheet(_grey)
            _card.titleLabel.setStyleSheet(_grey)

        # === Environment — Python Path ===
        self.pyGroup = SettingCardGroup(t("env_python", "Python Path"), self.scrollWidget)

        self.trtSysPythonCard = SettingCard(
            FluentIcon.COMMAND_PROMPT,
            "System Python",
            "—",
            self.pyGroup,
        )

        self.trtInternalPythonCard = SettingCard(
            FluentIcon.COMMAND_PROMPT,
            "Internal Python",
            "—",
            self.pyGroup,
        )

        # === 關於內容（無群組標題）===
        self.aboutTitle = SubtitleLabel(t("about_title"))
        self.aboutSubtitle = CaptionLabel(t("about_subtitle"))
        self.aboutSubtitle.setWordWrap(True)
        self.versionLabel = BodyLabel(f"{t('version_info')} {__version__}")

        # 社群連結
        self.communityLabel = BodyLabel(t("community_links"))
        self.communityLabel.setStyleSheet("font-weight: bold; margin-top: 16px;")

        # 社群按鈕
        self.base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        self.discordBtn = PushButton(t("discord"))
        self._updateDiscordIcon()

        self.githubBtn = PushButton(t("github"))
        self.githubBtn.setIcon(FluentIcon.GITHUB)

        self.discordOriginalBtn = PushButton(t("discord_original", "Discord (Original)"))
        self._updateDiscordOriginalIcon()

        self.githubOriginalBtn = PushButton(t("github_original", "Github (Original)"))
        self.githubOriginalBtn.setIcon(FluentIcon.GITHUB)
    
    def _initLayout(self):
        """排版所有控制項"""
        # Application settings
        self.appSettingsGroup.addSettingCard(self.languageCard)
        self.appSettingsGroup.addSettingCard(self.showConsoleCard)
        self.appSettingsGroup.addSettingCard(self.openLogCard)
        self.appSettingsGroup.addSettingCard(self.exitSaveCard)
        self.addContent(self.appSettingsGroup)
        self.addContent(self.appearanceGroup)

        # Performance
        self.perfGroup.addSettingCard(self.threadPriorityCard)
        self.perfGroup.addSettingCard(self.switchIntervalCard)
        self.perfGroup.addSettingCard(self.gpuPreprocessCard)
        self.perfGroup.addSettingCard(self.pipelineCard)
        self.addContent(self.perfGroup)

        # Attachment icon library
        self.attachGroup.addSettingCard(self.attachIconsCard)
        self.attachGroup.addSettingCard(self.recoilImportCard)
        self.addContent(self.attachGroup)

        # 程式控制

        # Remote Control
        self.webControlGroup.addSettingCard(self.webControlEnableCard)
        self.webControlGroup.addSettingCard(self.webControlPortCard)
        self.webControlGroup.addSettingCard(self.webControlTokenCard)
        self.webControlGroup.addSettingCard(self.webControlConnectCard)
        self.addContent(self.webControlGroup)

        # Environment — TensorRT
        self.trtGroup.addSettingCard(self.trtStatusCard)
        self.trtGroup.addSettingCard(self.trtVersionCard)
        self.trtGroup.addSettingCard(self.trtLibsCard)
        self.trtGroup.addSettingCard(self.trtCacheCard)
        self.trtGroup.addSettingCard(self.trtAppdataCard)
        self.addContent(self.trtGroup)

        # Environment — DirectML
        self.dmlGroup.addSettingCard(self.dmlStatusCard)
        self.dmlGroup.addSettingCard(self.dmlDllCard)
        self.dmlGroup.addSettingCard(self.dmlEmbeddedPathCard)
        self.addContent(self.dmlGroup)

        # Environment — Python Path
        self.pyGroup.addSettingCard(self.trtSysPythonCard)
        self.pyGroup.addSettingCard(self.trtInternalPythonCard)
        self.addContent(self.pyGroup)

        # MAKCU Hardware
        self.makcuHwGroup.addSettingCard(self.makcuHwStatusCard)
        self.makcuHwGroup.addSettingCard(self.makcuHwPortCard)
        self.makcuHwGroup.addSettingCard(self.makcuHwBaudCard)
        self.makcuHwGroup.addSettingCard(self.makcuHwVerCard)
        self.makcuHwGroup.addSettingCard(self.makcuHwModelCard)
        self.makcuHwGroup.addSettingCard(self.makcuHwVendorCard)
        self.makcuHwGroup.addSettingCard(self.makcuHwTempCard)
        self.addContent(self.makcuHwGroup)

        # 關於區塊的內容（無群組標題）
        aboutWidget = QWidget()
        aboutWidget.setStyleSheet("background: transparent;")
        aboutLayout = QVBoxLayout(aboutWidget)
        aboutLayout.setContentsMargins(16, 16, 16, 16)
        aboutLayout.setSpacing(8)
        aboutLayout.addWidget(self.aboutTitle)
        aboutLayout.addWidget(self.aboutSubtitle)
        aboutLayout.addWidget(self.versionLabel)
        aboutLayout.addWidget(self.communityLabel)

        # 社群按鈕區
        btnLayout = QHBoxLayout()
        btnLayout.setSpacing(12)
        btnLayout.addWidget(self.discordBtn)
        btnLayout.addWidget(self.githubBtn)
        btnLayout.addWidget(self.discordOriginalBtn)
        btnLayout.addWidget(self.githubOriginalBtn)
        btnLayout.addStretch(1)
        aboutLayout.addLayout(btnLayout)

        self.scrollLayout.addWidget(aboutWidget)

        self.scrollLayout.addStretch(1)
    
    def _markAdvancedCards(self):
        """Fine-tuning cards that only show with the global "Show advanced settings" switch
        (components/advanced.py). Their values are never touched; the page's own visibility
        rules keep working underneath."""
        self.markAdvancedAttrs(*"""
pyGroup trtLibsCard trtCacheCard trtAppdataCard dmlEmbeddedPathCard webControlPortCard windowAlphaCard
            """.split())

    def _connectSignals(self):
        """連接信號"""
        # Language
        self.languageBtn.clicked.connect(self._onChangeLanguage)

        # Performance
        self.threadPriorityCombo.currentTextChanged.connect(self._onThreadPriorityChanged)
        self.switchIntervalCombo.currentIndexChanged.connect(self._onSwitchIntervalChanged)
        self.gpuPreprocessCard.checkedChanged.connect(self._onGpuPreprocessChanged)

        # Attachment icons
        self.attachIconsBtn.clicked.connect(self._onBuildAttachmentIcons)
        self.recoilImportBtn.clicked.connect(self._onImportRecoil)

        # 程式控制
        self.showConsoleCard.checkedChanged.connect(self._onShowConsoleChanged)
        self.exitSaveBtn.clicked.connect(self._onExitSave)
        self.openLogBtn.clicked.connect(self._onOpenLogFolder)

        # Remote Control (Web Control API)
        self.webControlEnableCard.checkedChanged.connect(self._onWebControlEnableChanged)
        self.webControlPortSpin.valueChanged.connect(self._onWebControlPortChanged)
        self.webControlCopyTokenBtn.clicked.connect(self._onWebControlCopyToken)
        self.webControlRegenTokenBtn.clicked.connect(self._onWebControlRegenerateToken)
        self.webControlOpenBtn.clicked.connect(self._onWebControlOpen)

        # TensorRT 環境檢查
        self.trtRecheckBtn.clicked.connect(self._checkTensorRT)
        # The check imports tensorrt and probes DLL folders; run it just after the window is up instead of
        # while the page is being constructed (the cards fill in a moment later).
        from PyQt6.QtCore import QTimer as _TrtTimer
        _TrtTimer.singleShot(1500, self._checkTensorRT)

        # MAKCU Hardware — auto-refresh every 3 s
        from PyQt6.QtCore import QTimer as _QTimer
        self._makcuHwTimer = _QTimer(self)
        self._makcuHwTimer.timeout.connect(self._refreshMakcuHwInfo)
        self._makcuHwTimer.start(3000)

        # 社群按鈕
        self.discordBtn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://discord.gg/DpcqaQEj5b")))
        self.githubBtn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://github.com/Chr0mX/Axiom-AI-Aimbot")))
        self.discordOriginalBtn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://discord.gg/h4dEh3b8Bt")))
        self.githubOriginalBtn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://github.com/iisHong0w0/Axiom-AI-Aimbot")))
    
    def _loadFromConfig(self):
        """從 Config 載入值"""
        if not self._config:
            return

        self.showConsoleCard.setChecked(self._config.show_console)
        self.appearanceGroup.setConfig(self._config)

        _prio_rev = {"normal": "Normal", "above_normal": "Above Normal",
                     "high": "High", "time_critical": "Time Critical"}
        self.threadPriorityCombo.blockSignals(True)
        self.threadPriorityCombo.setCurrentText(
            _prio_rev.get(getattr(self._config, 'thread_priority', 'high'), "High"))
        self.threadPriorityCombo.blockSignals(False)

        from core.perf_tuning import SWITCH_INTERVAL_CHOICES_MS, normalize_switch_interval_ms
        self.switchIntervalCombo.blockSignals(True)
        self.switchIntervalCombo.setCurrentIndex(
            SWITCH_INTERVAL_CHOICES_MS.index(normalize_switch_interval_ms(getattr(self._config, 'switch_interval_ms', 0))))
        self.switchIntervalCombo.blockSignals(False)
        self.gpuPreprocessCard.blockSignals(True)
        self.gpuPreprocessCard.setChecked(bool(getattr(self._config, 'gpu_preprocess_enabled', False)))
        self.gpuPreprocessCard.blockSignals(False)

        web_control_on = bool(getattr(self._config, 'web_control_enabled', False))
        self.webControlEnableCard.setChecked(web_control_on)
        self.webControlPortSpin.blockSignals(True)
        self.webControlPortSpin.setValue(int(getattr(self._config, 'web_control_port', 8090)))
        self.webControlPortSpin.blockSignals(False)
        self.webControlTokenCard.contentLabel.setText(
            getattr(self._config, 'web_control_token', '') or t("web_control_token_none", "(generated on first enable)"))
        self._updateWebControlVisibility(web_control_on)
        self._refreshWebControlConnect()

        # Labels only: the device query (150 ms wait) runs from the 3 s
        # timer while this page is visible, not on every 1 s refresh.
        self._refreshMakcuHwInfo(query=False)
    
    # === 回調函數 ===
    def _onChangeLanguage(self):
        try:
            from ..components.language_dialog import LanguageDialog
            from ..language_manager import getLanguageManager
            mgr = getLanguageManager()
            current = mgr.currentLanguage
            dlg = LanguageDialog(current, parent=self)
            dlg.languageChanged.connect(mgr.setLanguage)
            dlg.exec()
        except Exception as e:
            logger.warning("[Language] Failed to open language dialog: %s", e, exc_info=True)

    @staticmethod
    def _switchIntervalLabels():
        return [t("switch_interval_default", "Default (5 ms)"), "2 ms", "1 ms", "0.5 ms"]

    def _onSwitchIntervalChanged(self, index):
        if not self._config or index < 0:
            return
        from core import perf_tuning
        self._config.switch_interval_ms = perf_tuning.SWITCH_INTERVAL_CHOICES_MS[index]
        perf_tuning.apply_switch_interval(self._config)          # takes effect immediately

    def _onGpuPreprocessChanged(self, checked):
        if self._config:
            self._config.gpu_preprocess_enabled = bool(checked)         # the preprocess worker re-reads it per frame

    def _onThreadPriorityChanged(self, text):
        if not self._config:
            return
        _prio_map = {"Normal": "normal", "Above Normal": "above_normal",
                     "High": "high", "Time Critical": "time_critical"}
        self._config.thread_priority = _prio_map.get(text, "high")

    def _onShowConsoleChanged(self, checked):
        if self._config:
            self._config.show_console = checked
            # 實際顯示/隱藏終端視窗
            try:
                from win_utils.console import show_console, hide_console
                if checked:
                    show_console()
                else:
                    hide_console()
            except Exception:
                logger.warning("[Console] could not show/hide the console window", exc_info=True)

    def _onOpenLogFolder(self):
        """Open user/logs in the file manager (the log file and, after a crash, the crash report)."""
        from core import crash_handlers
        folder = crash_handlers.logs_dir(create=True)
        try:
            os.startfile(folder)                       # Windows; this is the host machine, not a remote browser
        except Exception:                              # noqa: BLE001 - no startfile off Windows
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _onExitSave(self):
        """離開並儲存"""
        window = self.window()
        if window:
            # 儲存設定
            from core.config import save_config
            if self._config:
                save_config(self._config)
            # 關閉視窗
            window.close()

    # === Remote Control (Web Control API) ===
    def _updateWebControlVisibility(self, enabled: bool):
        """Port / token / connect only exist while the server is switched on (hidden, values kept)."""
        for card in (self.webControlPortCard, self.webControlTokenCard, self.webControlConnectCard):
            card.setVisible(bool(enabled))

    def _onWebControlEnableChanged(self, checked):
        if self._config:
            self._config.web_control_enabled = bool(checked)
        self._updateWebControlVisibility(bool(checked))
        try:
            from core import web_control_server
            if checked:
                started = web_control_server.start(self._config)
                # start() auto-generates a token the first time it's empty —
                # reflect whatever it actually ended up with.
                self.webControlTokenCard.contentLabel.setText(
                    getattr(self._config, 'web_control_token', '') or "—")
                if not started:
                    self._webControlStartFailed(web_control_server.last_error())
            else:
                web_control_server.stop()
        except Exception:
            logger.warning("[WebControl] failed to start/stop", exc_info=True)
        self._refreshWebControlConnect()

    def _webControlStartFailed(self, reason: str) -> None:
        """The server did not come up (port taken, fastapi missing, ...): say why, and put the switch back to off so
        the page matches reality (a saved "on" would retry and fail again at every launch)."""
        from ..components.notify import notify
        notify(self, "error", t("web_control_start_failed", "Web Control could not start"),
               reason or t("start_failed_see_log", "See the log for details."))
        if self._config:
            self._config.web_control_enabled = False
        self.webControlEnableCard.blockSignals(True)          # not a user toggle: do not run the handler again
        self.webControlEnableCard.setChecked(False)
        self.webControlEnableCard.blockSignals(False)
        self._updateWebControlVisibility(False)

    def _onWebControlPortChanged(self, value):
        if self._config:
            self._config.web_control_port = int(value)
        self._webControlRestartTimer.start()

    def _restartWebControlIfRunning(self):
        # web_control_server.start() only binds a socket once — changing the
        # port on a live config does nothing on its own until an explicit
        # stop()+start() cycle, same as esp_server.py's own restart-on-
        # port-change path (visuals_page.py's _restartWebEspIfRunning).
        try:
            from core import web_control_server
            if web_control_server.is_running():
                web_control_server.stop()
                if not web_control_server.start(self._config):
                    self._webControlStartFailed(web_control_server.last_error())
        except Exception:
            logger.warning("[WebControl] failed to restart", exc_info=True)
        self._refreshWebControlConnect()

    def _onWebControlRegenerateToken(self):
        if not self._config:
            return
        import secrets
        self._config.web_control_token = secrets.token_urlsafe(24)
        self.webControlTokenCard.contentLabel.setText(self._config.web_control_token)
        try:
            from core import web_control_server
            if web_control_server.is_running():
                web_control_server.stop()
                if not web_control_server.start(self._config):
                    self._webControlStartFailed(web_control_server.last_error())
        except Exception:
            logger.warning("[WebControl] failed to apply the new token", exc_info=True)

    def _onWebControlCopyToken(self):
        if not self._config:
            return
        QApplication.clipboard().setText(getattr(self._config, 'web_control_token', '') or '')

    def _onWebControlOpen(self):
        try:
            from core import web_control_server
            url = web_control_server.connect_url()
        except Exception:
            url = ""
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _refreshWebControlConnect(self):
        try:
            from core import web_control_server
            running = web_control_server.is_running()
        except Exception:
            running = False
        self.webControlOpenBtn.setEnabled(running)

    def showEvent(self, event):
        super().showEvent(event)
        self._refreshMakcuHwInfo()
        self._refreshAttachmentIconsText()      # also picks up a library built with the command line tool

    def _onMakcuInfoReady(self, _result=None) -> None:
        self._makcuInfoBusy = False
        self._refreshMakcuHwInfo(query=False)

    def _refreshMakcuHwInfo(self, query: bool = True):
        """Update the MAKCU Hardware labels. query=True also asks the device
        for its info (version, temperature, ...) — only while this page is
        on screen, since that query blocks the UI for ~150 ms."""
        dash = "—"
        try:
            connected = is_makcu_connected()
        except Exception:
            connected = False

        # Hardware details only make sense while a MAKCU is in use (selected as the mouse method) or
        # connected; with another mouse method and no device the whole group is just noise.
        move_method = str(getattr(self._config, 'mouse_move_method', '')) if self._config else ''
        self.makcuHwGroup.setVisible(bool(connected or move_method == 'makcu'))

        if connected:
            self.makcuHwStatusCard.contentLabel.setText(t("connected", "Connected"))
            self.makcuHwStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        else:
            self.makcuHwStatusCard.contentLabel.setText(t("disconnected", "Disconnected"))
            self.makcuHwStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()};")

        port = getattr(_makcu_mouse, '_com_port', '') or (
            getattr(self._config, 'makcu_com_port', '') if self._config else '')
        self.makcuHwPortCard.contentLabel.setText(port or dash)

        baud = getattr(_makcu_mouse, '_baud_rate', None)
        if not baud:
            baud = getattr(self._config, 'makcu_baud_rate', 115200) if self._config else 115200
        self.makcuHwBaudCard.contentLabel.setText(f"{int(baud):,}")

        if connected and query and self.isVisible() and not self._makcuInfoBusy:
            # The device query waits for the reply (~150 ms on V3 firmware): ask on a worker and redraw when it is
            # back, instead of freezing the window (and the overlay that shares this thread) every 3 s.
            self._makcuInfoBusy = True
            run_in_worker(_makcu_mouse.query_info, on_done=self._onMakcuInfoReady,
                          on_error=self._onMakcuInfoReady, name="makcu-info")

        ver  = getattr(_makcu_mouse, 'version_string', '')
        info = getattr(_makcu_mouse, 'device_info', {})
        if not ver:
            ver = info.get('VERSION', dash)
        if info.get('FIRMWARE'):
            ver = f"{ver or 'MAK_API'} · fw {info['FIRMWARE']}"
        self.makcuHwVerCard.contentLabel.setText(ver or dash)
        self.makcuHwModelCard.contentLabel.setText(info.get('MODEL', dash))
        # V4/MAKXD reports no vendor; show its active routes + mouse polling instead.
        vendor = info.get('VENDOR')
        if not vendor and info.get('ROUTES'):
            vendor = f"routes {info['ROUTES']}"
            if info.get('MOUSE_POLL_HZ'):
                vendor += f" · mouse {info['MOUSE_POLL_HZ']} Hz"
        self.makcuHwVendorCard.contentLabel.setText(vendor or dash)
        temp = info.get('TEMP', '')
        self.makcuHwTempCard.contentLabel.setText(f"{temp} °C" if temp else dash)

    def _findTrtDllPath(self):
        """Locate the TensorRT inference DLL (nvinfer*) from pip-wheel installs."""
        try:
            # Check AppData AxiomAI path first (primary install location)
            localappdata = os.environ.get("LOCALAPPDATA", "")
            if localappdata:
                trt_libs = os.path.join(localappdata, "AxiomAI", "site-packages", "tensorrt_libs")
                if os.path.isdir(trt_libs):
                    for name in os.listdir(trt_libs):
                        low = name.lower()
                        if low.startswith("nvinfer") and low.endswith(".dll"):
                            return os.path.join(trt_libs, name)
                    return trt_libs

            import site
            site_dirs = list(site.getsitepackages())
            try:
                site_dirs.append(site.getusersitepackages())
            except (AttributeError, NotImplementedError):
                pass
            for sp in site_dirs:
                trt_libs = os.path.join(sp, "tensorrt_libs")
                if os.path.isdir(trt_libs):
                    for name in os.listdir(trt_libs):
                        low = name.lower()
                        if low.startswith("nvinfer") and low.endswith(".dll"):
                            return os.path.join(trt_libs, name)
                    return trt_libs
        except Exception:
            pass
        return None

    def _checkTensorRT(self):
        """Check whether TensorRT is installed and usable, then update the cards.

        Despite the name, this also refreshes the DirectML status/DLL-path/
        embedded-path content labels (dmlStatusCard/dmlDllCard/
        dmlEmbeddedPathCard) — the two environment checks share one method.
        """
        # ONNX Runtime provider availability
        provider_ok = False
        try:
            import onnxruntime as ort
            provider_ok = "TensorrtExecutionProvider" in ort.get_available_providers()
        except Exception:
            provider_ok = False

        # tensorrt python package + version
        trt_version = None
        try:
            import tensorrt as _trt
            trt_version = getattr(_trt, "__version__", None)
        except Exception:
            pass

        if not trt_version:
            dll = self._findTrtDllPath()
            if dll and sys.platform == "win32":
                try:
                    import win32api
                    info = win32api.GetFileVersionInfo(dll, "\\")
                    ms, ls = info["FileVersionMS"], info["FileVersionLS"]
                    trt_version = f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"
                except Exception:
                    pass
            if not trt_version and dll:
                import re as _re
                m = _re.search(r"nvinfer[_-](\d+[\.\d]*)", os.path.basename(dll))
                if m:
                    trt_version = m.group(1)

        dll_path = self._findTrtDllPath()
        installed = provider_ok and (dll_path is not None)

        if installed:
            self.trtStatusCard.contentLabel.setText(
                t("trt_installed", "✓ Installed — TensorrtExecutionProvider available"))
            self.trtStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        elif provider_ok and dll_path is None:
            self.trtStatusCard.contentLabel.setText(
                t("trt_provider_no_dll",
                  "⚠ Provider present but TensorRT DLLs not found — install tensorrt-cu12 wheels"))
            self.trtStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.WARNING.get()};")
        else:
            self.trtStatusCard.contentLabel.setText(
                t("trt_not_installed", "✗ Not installed — falls back to CUDA/CPU"))
            self.trtStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()};")

        self.trtVersionCard.contentLabel.setText(trt_version or "—")
        # Same green-found / red-missing colouring as the DirectML DLL path below.
        self.trtLibsCard.contentLabel.setText(dll_path or t("trt_not_found", "Not found"))
        self.trtLibsCard.contentLabel.setStyleSheet(
            f"color: {(ThemeColors.SUCCESS if dll_path else ThemeColors.ERROR).get()};")

        # Engine cache directory — the exact folder session_utils builds and
        # reads engines from (<Axiom>/trt_cache), not a separately derived one.
        try:
            from core.session_utils import _TRT_CACHE_DIR as cache_dir
        except Exception:
            from core.paths import project_root as _axiom_root
            cache_dir = os.path.join(_axiom_root(), "trt_cache")
        if os.path.isdir(cache_dir):
            self.trtCacheCard.contentLabel.setText(cache_dir)
            self.trtCacheCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        else:
            # Not an error: the folder is created by the first TensorRT build.
            self.trtCacheCard.contentLabel.setText(
                f"{cache_dir} " + t("trt_cache_not_created", "(created on the first TensorRT build)"))
            self.trtCacheCard.contentLabel.setStyleSheet(f"color: {ThemeColors.WARNING.get()};")

        # AppData packages path
        localappdata = os.environ.get("LOCALAPPDATA", "")
        appdata_pkg = os.path.join(localappdata, "AxiomAI", "site-packages") if localappdata else ""
        if appdata_pkg and os.path.isdir(appdata_pkg):
            self.trtAppdataCard.contentLabel.setText(appdata_pkg)
            self.trtAppdataCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        else:
            self.trtAppdataCard.contentLabel.setText(appdata_pkg or "LOCALAPPDATA not set")
            self.trtAppdataCard.contentLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()};")

        # Compute DML paths early so status block can use them
        embedded_site = os.path.join(src_dir(), "python", "Lib", "site-packages")
        dml_dll = os.path.join(embedded_site, "onnxruntime", "capi", "DirectML.dll")
        dml_installed = os.path.exists(dml_dll)

        # DirectML status
        try:
            import onnxruntime as _ort2
            dml_ok = "DmlExecutionProvider" in _ort2.get_available_providers()
        except Exception:
            dml_ok = False
        configured_backend = os.environ.get("AXIOM_BACKEND", "auto")
        if dml_ok:
            self.dmlStatusCard.contentLabel.setText(
                t("dml_available", "✓ DmlExecutionProvider active"))
            self.dmlStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        elif dml_installed:
            self.dmlStatusCard.contentLabel.setText(
                t("dml_installed_inactive", "✓ Installed — set backend to DirectML to activate"))
            self.dmlStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        elif configured_backend == "directml":
            self.dmlStatusCard.contentLabel.setText(
                t("dml_restart_required", "⚠ Restart required — DirectML takes effect on next launch"))
            self.dmlStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.WARNING.get()};")
        else:
            self.dmlStatusCard.contentLabel.setText(
                t("dml_not_available", "✗ Not installed"))
            self.dmlStatusCard.contentLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()};")

        # DirectML DLL path
        if os.path.exists(dml_dll):
            self.dmlDllCard.contentLabel.setText(dml_dll)
            self.dmlDllCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        else:
            self.dmlDllCard.contentLabel.setText(t("dml_not_found", "Not found"))
            self.dmlDllCard.contentLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()};")

        # Embedded onnxruntime-directml site-packages path
        if os.path.isdir(embedded_site):
            self.dmlEmbeddedPathCard.contentLabel.setText(embedded_site)
            self.dmlEmbeddedPathCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        else:
            self.dmlEmbeddedPathCard.contentLabel.setText(t("dml_not_found", "Not found"))
            self.dmlEmbeddedPathCard.contentLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()};")

        # System Python — search Windows PATH, skipping the embedded interpreter
        import shutil as _shutil
        embedded_python_dir = os.path.abspath(os.path.join(src_dir(), "python"))
        sys_python = None
        for _name in ("python3", "python"):
            _found = _shutil.which(_name)
            if _found and not os.path.abspath(_found).startswith(embedded_python_dir):
                sys_python = _found
                break
        self.trtSysPythonCard.contentLabel.setText(sys_python or "Not found in PATH")
        self.trtSysPythonCard.contentLabel.setStyleSheet(
            f"color: {ThemeColors.SUCCESS.get()};" if sys_python else f"color: {ThemeColors.ERROR.get()};")

        # Internal/Embedded Python (<Axiom>/src/python/python.exe)
        internal_python = os.path.join(src_dir(), "python", "python.exe")
        if os.path.exists(internal_python):
            self.trtInternalPythonCard.contentLabel.setText(internal_python)
            self.trtInternalPythonCard.contentLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()};")
        else:
            self.trtInternalPythonCard.contentLabel.setText(f"{internal_python}  (not found)")
            self.trtInternalPythonCard.contentLabel.setStyleSheet(f"color: {ThemeColors.WARNING.get()};")

    def _updateDiscordIcon(self):
        """根據當前主題更新 Discord 圖標顏色"""
        if isDarkTheme():
            icon_file = "discord_white.svg"
        else:
            icon_file = "discord.svg"
        icon_path = os.path.join(self.base_path, "assets", icon_file)
        if os.path.exists(icon_path):
            self.discordBtn.setIcon(QIcon(icon_path))

    def _updateDiscordOriginalIcon(self):
        """根據當前主題更新 Discord (Original) 圖標顏色"""
        if isDarkTheme():
            icon_file = "discord_white.svg"
        else:
            icon_file = "discord.svg"
        icon_path = os.path.join(self.base_path, "assets", icon_file)
        if os.path.exists(icon_path):
            self.discordOriginalBtn.setIcon(QIcon(icon_path))

    def _pipelineSummary(self):
        from core import pipeline_stats as _ps
        cfg = getattr(self, "_config", None)
        return _ps.fresh(cfg) if cfg is not None else {}

    def _refreshPipelineText(self):
        """1 s timer; only does work while this page is visible."""
        if not self.isVisible():
            return
        from core import pipeline_stats as _ps
        summ = self._pipelineSummary()
        base = t("pipeline_timing_desc", "Where each frame's time goes while detection runs.")
        if not summ:
            self.pipelineCard.contentLabel.setText(base + "  " + t("pipeline_no_data", "No data yet."))
            return
        parts = [f"{k} {summ[k]['p50']:.1f}/{summ[k]['p95']:.1f}" for k in _ps.STAGES if k in summ and k not in ("loop_period", "frame_age")]
        sl = _ps.slowest(summ)
        self.pipelineCard.contentLabel.setText(base + " p50/p95 ms: " + ", ".join(parts) + (f". Slowest: {sl}" if sl else ""))

    def _onCopyPipelineReport(self):
        from core import pipeline_stats as _ps
        cfg = getattr(self, "_config", None)
        summ = self._pipelineSummary()
        ctx = {}
        if cfg is not None:
            ctx = {"version": __version__, "capture": getattr(cfg, "screenshot_method", ""),
                   "provider": getattr(cfg, "current_provider", ""), "model": os.path.basename(str(getattr(cfg, "model_path", ""))),
                   "capture_fps_limit": round(1.0 / cfg.screenshot_interval) if getattr(cfg, "screenshot_interval", 0) else "",
                   "fov_size": getattr(cfg, "fov_size", ""), "model_input": getattr(cfg, "model_input_size", "")}
        QApplication.clipboard().setText(_ps.format_report(summ, ctx) if summ else "No pipeline data yet (detection must be running).")
        from ..components.notify import notify
        notify(self, "success", t("pipeline_timing", "Pipeline Timing"), t("pipeline_copied", "Report copied to the clipboard"))

    def _refreshAttachmentIconsText(self):
        """Description + button text of the Attachment Icons card from what is on disk."""
        from core import attachment_icon_builder as _aib
        from core import attachment_icons as _ai
        icons, items = _aib.library_status(_ai.library_dir())
        base = t("attach_icons_desc", _ATTACH_DESC)
        if icons:
            status = t("attach_icons_ready", "{items} attachments ready ({icons} icons).").format(items=items, icons=icons)
            btn = t("attach_icons_rebuild", "Rebuild from zip…")
        else:
            status = t("attach_icons_none", "Not built yet.")
            btn = t("attach_icons_build", "Build from zip…")
        self.attachIconsCard.contentLabel.setText(base + "  " + status)
        self.attachIconsBtn.setText(btn)

    def _onBuildAttachmentIcons(self):
        """Pick the icon pack zip and build the library synchronously (a few dozen tiny SVGs)."""
        from core import attachment_icon_builder as _aib
        from core import attachment_icons as _ai
        from ..components.notify import notify
        from ..components.svg_mask import render_svg_mask
        path, _ = QFileDialog.getOpenFileName(
            self, t("attach_icons_pick", "Select the attachment icon pack"), "", "Zip archives (*.zip)")
        if not path:
            return
        title = t("attach_icons_title", "Attachment Icons")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = _aib.build_library(path, _ai.library_dir(), render_svg_mask, force=True)
        except _aib.BuildError as e:
            notify(self, "error", title, f"{t('attach_icons_failed', 'Could not build the library')}: {e}")
            return
        except Exception as e:  # noqa: BLE001 - a missing cv2 or a Qt problem must show, not crash the page
            notify(self, "error", title, f"{t('attach_icons_failed', 'Could not build the library')}: {type(e).__name__}")
            return
        finally:
            QApplication.restoreOverrideCursor()
            self._refreshAttachmentIconsText()
        notify(self, "success", title,
               t("attach_icons_built", "{items} attachments built ({icons} icons).").format(items=res.items, icons=res.icons))

    def _refreshRecoilImportText(self):
        """Description of the Recoil Patterns card: how many weapons already have a pattern."""
        from core import recoil_import as _ri
        from core.paths import user_path
        n = 0
        try:
            p = user_path("weapon_profiles.json")
            if os.path.exists(p):
                n = _ri.count_patterns(_ri.read_json(p))
        except (OSError, ValueError):
            n = 0
        base = t("recoil_import_desc", _RECOIL_IMPORT_DESC)
        status = (t("recoil_import_status", "{n} weapons have a pattern.").format(n=n) if n
                  else t("recoil_import_none", "No patterns yet."))
        self.recoilImportCard.contentLabel.setText(base + "  " + status)

    def _onImportRecoil(self):
        """Pick a trajectory JSON and merge its auto/burst patterns into user/weapon_profiles.json."""
        from core import recoil_import as _ri
        from ..components.notify import notify
        title = t("recoil_import_title", "Recoil Patterns")
        path, _ = QFileDialog.getOpenFileName(
            self, t("recoil_import_pick", "Select the recoil trajectory file"), "", "JSON Files (*.json)")
        if not path:
            return
        force = False
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = _ri.run_import(path, dry_run=False, force=False)
        finally:
            QApplication.restoreOverrideCursor()
        if res.error:
            notify(self, "error", title, f"{t('recoil_import_failed', 'Could not import')}: {res.error}")
            self._refreshRecoilImportText()
            return
        if res.blocked:
            ask = QMessageBox.question(
                self, title,
                t("recoil_import_replace", "{n} weapons already have a pattern. Replace them?").format(n=res.blocked),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if ask == QMessageBox.StandardButton.Yes:
                force = True
        if force:
            res = _ri.run_import(path, force=True)
            if res.error:
                notify(self, "error", title, f"{t('recoil_import_failed', 'Could not import')}: {res.error}")
                self._refreshRecoilImportText()
                return
        self._refreshRecoilImportText()
        if not res.imports:
            notify(self, "warning", title, t("recoil_import_nothing", "No weapons imported ({n} skipped).").format(n=len(res.skipped)))
            return
        notify(self, "success", title,
               t("recoil_import_done", "{n} weapons imported, {s} skipped. Set Recoil Scale on the Aim page.")
               .format(n=len(res.imports), s=len(res.skipped)))

    def retranslateUi(self):
        """刷新翻譯"""
        super().retranslateUi()
        self.appearanceGroup.retranslate()
        self.recoilImportCard.titleLabel.setText(t("recoil_import_title", "Recoil Patterns"))
        self.recoilImportBtn.setText(t("recoil_import_btn", "Import from JSON…"))
        self._refreshRecoilImportText()
        self.attachGroup.titleLabel.setText(t("attach_icons_group", "Weapon HUD"))
        self.attachIconsCard.titleLabel.setText(t("attach_icons_title", "Attachment Icons"))
        self._refreshAttachmentIconsText()

        # 群組標題
        self.appSettingsGroup.titleLabel.setText(t("app_settings", "Application"))
        self.languageCard.titleLabel.setText(t("language_settings", "Language"))
        self.languageBtn.setText(t("change_language", "Change Language"))

        # Performance
        self.perfGroup.titleLabel.setText(t("performance_settings", "Performance"))
        self.threadPriorityCard.titleLabel.setText(t("thread_priority", "Thread Priority"))
        self.threadPriorityCard.contentLabel.setText(
            t("thread_priority_desc", "CPU priority for inference, capture and preprocess threads. Takes effect on next inference start."))
        self.switchIntervalCard.titleLabel.setText(t("switch_interval", "GIL Switch Interval"))
        self.switchIntervalCard.contentLabel.setText(
            t("switch_interval_desc", "How long a Python thread may hold the GIL before another can take over. Shorter can smooth out latency spikes (compare Pipeline Timing p99). Applies immediately."))
        self.gpuPreprocessCard.titleLabel.setText(t("gpu_preprocess", "GPU Preprocessing"))
        self.gpuPreprocessCard.contentLabel.setText(
            t("gpu_preprocess_desc", "Colour swap, scaling and upload of each frame on the GPU instead of the CPU (CUDA / TensorRT only, falls back automatically). Compare the Preprocess row in Pipeline Timing."))
        _si = self.switchIntervalCombo.currentIndex()
        self.switchIntervalCombo.blockSignals(True)
        self.switchIntervalCombo.setItemText(0, t("switch_interval_default", "Default (5 ms)"))
        self.switchIntervalCombo.setCurrentIndex(_si)
        self.switchIntervalCombo.blockSignals(False)

        # 程式控制
        self.showConsoleCard.titleLabel.setText(t("show_console"))
        self.showConsoleCard.contentLabel.setText(
            t("show_console_desc", "Log window. The app keeps running while text in this window is selected."))
        self.openLogCard.titleLabel.setText(t("open_log_folder", "Log Files"))
        self.openLogCard.contentLabel.setText(
            t("open_log_folder_desc", "Where Axiom writes its log (axiom.log) and, after a crash, crash.log. Attach them when reporting a problem."))
        self.openLogBtn.setText(t("open_log_folder_btn", "Open"))
        self.exitSaveCard.titleLabel.setText(t("exit_and_save"))
        self.exitSaveBtn.setText(t("exit_and_save").replace("&", "&&"))   # a bare & would be a mnemonic

        # Remote Control (Web Control API)
        self.webControlGroup.titleLabel.setText(t("web_control_settings", "Remote Control"))
        self.webControlEnableCard.titleLabel.setText(t("web_control_enabled", "Enable Web Control"))
        self.webControlEnableCard.contentLabel.setText(
            t("web_control_desc", "Let a browser on your LAN control main functions (always-aim, status) over a token-authenticated API."))
        self.webControlPortCard.titleLabel.setText(t("web_control_port", "Port"))
        self.webControlPortCard.contentLabel.setText(t("web_control_port_desc", "Port the control API listens on."))
        self.webControlCopyTokenBtn.setText(t("web_control_copy", "Copy"))
        self.webControlRegenTokenBtn.setText(t("web_control_regenerate", "Regenerate"))
        self.webControlTokenCard.titleLabel.setText(t("web_control_token", "Access Token"))
        self.webControlTokenCard.contentLabel.setText(
            (getattr(self._config, 'web_control_token', '') if self._config else '')
            or t("web_control_token_none", "(generated on first enable)"))
        self.webControlOpenBtn.setText(t("web_control_open", "Open in browser"))
        self.webControlConnectCard.titleLabel.setText(t("web_control_connect", "Connect"))
        self.webControlConnectCard.contentLabel.setText(
            t("web_control_connect_desc", "Open this URL on the same PC, or on any device on your LAN."))

        # TensorRT 環境
        self.trtGroup.titleLabel.setText(t("env_trt", "TensorRT"))
        self.pyGroup.titleLabel.setText(t("env_python", "Python Path"))
        self.trtStatusCard.titleLabel.setText(t("trt_status", "TensorRT Status"))
        self.trtVersionCard.titleLabel.setText(t("trt_version", "TensorRT Version"))
        self.trtLibsCard.titleLabel.setText(t("trt_libs_path", "TensorRT DLL Path"))
        self.trtCacheCard.titleLabel.setText(t("trt_cache_path", "Engine Cache Path"))
        self.trtRecheckBtn.setText(t("trt_recheck", "Re-check"))

        # DirectML — title/description labels only; content labels are
        # refreshed by _checkTensorRT() below (it checks DML too despite
        # the name — see that method).
        self.dmlGroup.titleLabel.setText(t("env_dml", "DirectML"))
        self.dmlStatusCard.titleLabel.setText(t("dml_status", "DirectML Status"))
        self.dmlDllCard.titleLabel.setText(t("dml_dll_path", "DirectML DLL Path"))
        self.dmlEmbeddedPathCard.titleLabel.setText(t("dml_embedded_path", "Embedded ORT-DirectML Path"))

        self.pipelineCard.titleLabel.setText(t("pipeline_timing", "Pipeline Timing"))
        self.pipelineCopyBtn.setText(t("pipeline_copy", "Copy report"))
        self._checkTensorRT()

        # 關於內容
        self.aboutTitle.setText(t("about_title"))
        self.aboutSubtitle.setText(t("about_subtitle"))
        self.versionLabel.setText(f"{t('version_info')} {__version__}")
        self.communityLabel.setText(t("community_links"))
        self.discordBtn.setText(t("discord"))
        self.githubBtn.setText(t("github"))
        self.discordOriginalBtn.setText(t("discord_original", "Discord (Original)"))
        self.githubOriginalBtn.setText(t("github_original", "Github (Original)"))

        # MAKCU Hardware
        self.makcuHwGroup.titleLabel.setText(t("makcu_hw_info", "MAKCU Hardware"))
        self.makcuHwStatusCard.titleLabel.setText(t("makcu_hw_status", "Status"))
        self.makcuHwPortCard.titleLabel.setText(t("makcu_hw_port", "COM Port"))
        self.makcuHwBaudCard.titleLabel.setText(t("makcu_hw_baud", "Baud Rate"))
        self.makcuHwVerCard.titleLabel.setText(t("makcu_hw_ver", "Version"))
        self.makcuHwModelCard.titleLabel.setText(t("makcu_hw_model", "Model"))
        self.makcuHwVendorCard.titleLabel.setText(t("makcu_hw_vendor", "Vendor"))
        self.makcuHwTempCard.titleLabel.setText(t("makcu_hw_temp", "Temperature"))

        # 更新 Discord 圖標
        self._updateDiscordIcon()
        self._updateDiscordOriginalIcon()
