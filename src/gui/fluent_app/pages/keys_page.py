# keys_page.py
"""Hardware Output page — keybinds, MAKCU connection + keys"""

import time

from PyQt6.QtCore import Qt, pyqtSignal, QTimer, QThread
from PyQt6.QtWidgets import QFrame, QHBoxLayout
from qfluentwidgets import (
    FluentIcon,
    PushButton, BodyLabel, ComboBox, LineEdit, SegmentedWidget,
)
from ..components.ui_kit import SettingCard, SwitchSettingCard, SettingCardGroup

from ..components.slider_spin_card import SliderDoubleSpinCard, SliderSpinCard

from ..base_page import BasePage
from ..components.combo_utils import reset_items
from ..components.notify import notify
from ..components.workers import track as _track_worker
from ..language_manager import t
from .mouse_profile_view import MouseProfileView
from ..theme_colors import ThemeColors

# 手柄按鍵讀取
from win_utils.gamepad_input import (
    is_gamepad_vk, poll_pressed_gamepad_button, GP_VK_TRANSLATION_MAP,
)

MOUSE_VK_BIND_OPTIONS = (
    (0x01, "Mouse Left"),
    (0x02, "Mouse Right"),
    (0x04, "Mouse Middle"),
    (0x05, "Mouse X1"),
    (0x06, "Mouse X2"),
)

# MAKCU mouse-button combo options (label, VK code)
_MAKCU_BTN_OPTIONS = [
    ("Left",   0x01),
    ("Right",  0x02),
    ("Middle", 0x04),
    ("Side 1", 0x05),
    ("Side 2", 0x06),
    ("None",   0x00),
]

# MAKCU aim-trigger combo options (label, config string)
_MAKCU_TRIGGER_OPTIONS = [
    ("Left",   "lmb"),
    ("Right",  "rmb"),
    ("Middle", "mmb"),
    ("Off",    "off"),
]

# MAKCU connection transport (label, config string)
_MAKCU_TRANSPORT_OPTIONS = [
    ("USB (COM)", "serial"),
    ("UDP (network)", "udp"),
]

# MAKCU Always-Aim button combo options (label, config string) — a
# separate, optional activation path alongside the plain Always Aim
# checkbox, bindable to any of the MAKCU stream's four physical buttons
# (Left/Right alongside the original two side buttons).
_MAKCU_ALWAYS_AIM_OPTIONS = [
    ("Off",    "off"),
    ("Left",   "lmb"),
    ("Right",  "rmb"),
    ("Middle", "mmb"),
    ("Side 1", "side1"),
    ("Side 2", "side2"),
]


# 虛擬鍵碼對應翻譯 key 表
VK_CODE_TRANSLATION_MAP = {
    0x00: "key_none",
    0x01: "key_mouse_left",
    0x02: "key_mouse_right",
    0x04: "key_mouse_middle",
    0x05: "key_mouse_x1",
    0x06: "key_mouse_x2",
    0x08: "key_backspace",
    0x09: "key_tab",
    0x0D: "key_enter",
    0x10: "key_shift",
    0x11: "key_ctrl",
    0x12: "key_alt",
    0x14: "key_caps_lock",
    0x1B: "key_esc",
    0x20: "key_space",
    0x25: "key_left",
    0x26: "key_up",
    0x27: "key_right",
    0x28: "key_down",
    0x2D: "key_insert",
    0x2E: "key_delete",
}
# 合併手柄按鍵翻譯
VK_CODE_TRANSLATION_MAP.update(GP_VK_TRANSLATION_MAP)


def vk_to_name(vk_code: int) -> str:
    """將虛擬鍵碼轉換為可讀名稱（支援翻譯，包含手柄）"""
    # 特殊鍵使用翻譯（包含手柄按鍵）
    if vk_code in VK_CODE_TRANSLATION_MAP:
        return t(VK_CODE_TRANSLATION_MAP[vk_code])
    # 手柄按鍵回退顯示
    if is_gamepad_vk(vk_code):
        return f"\U0001f3ae 0x{vk_code:04X}"
    # 字母 A-Z
    if 0x41 <= vk_code <= 0x5A:
        return chr(vk_code)
    # 數字 0-9
    if 0x30 <= vk_code <= 0x39:
        return chr(vk_code)
    # F1-F12
    if 0x70 <= vk_code <= 0x7B:
        return f"F{vk_code - 0x70 + 1}"
    # 未知鍵碼
    return f"0x{vk_code:02X}"


class KeyBindButton(PushButton):
    """按鍵綁定按鈕（支援右鍵清除）"""
    keyBound = pyqtSignal(int)  # 發送虛擬鍵碼

    def __init__(self, parent=None):
        super().__init__(parent)
        self._vkCode = 0
        self._listening = False
        self.setMinimumWidth(120)
        self.clicked.connect(self._startListening)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._showContextMenu)

        # 手柄輪詢計時器
        self._gamepadTimer = QTimer(self)
        self._gamepadTimer.setInterval(50)  # 50ms 輪詢
        self._gamepadTimer.timeout.connect(self._pollGamepad)

    def setVkCode(self, vk_code: int):
        """設定虛擬鍵碼"""
        self._vkCode = vk_code
        self._updateText()

    def _updateText(self):
        """更新按鈕文字"""
        self.setText(vk_to_name(self._vkCode))

    def _startListening(self):
        """開始監聽按鍵"""
        self._listening = True
        self.setText(t("key_press_to_bind"))
        self.setFocus()

        # 記錄目前按下的所有鍵，避免一進監聽就偵測到（例如某些滑鼠微動延遲釋放）
        import win32api
        self._initial_keys = set()
        for i in range(1, 255):
            if (win32api.GetAsyncKeyState(i) & 0x8000) != 0:
                self._initial_keys.add(i)

        # 啟動輸入輪詢（包含手柄、滑鼠、全局鍵盤）
        self._gamepadTimer.start()

    def _stopListening(self):
        """停止監聽，釋放滑鼠和鍵盤抓取"""
        self._listening = False
        self._gamepadTimer.stop()

    def _showContextMenu(self, pos):
        """顯示右鍵選單"""
        from PyQt6.QtWidgets import QMenu
        from PyQt6.QtGui import QAction
        menu = QMenu(self)

        # 快速綁定滑鼠按鍵（用於無法直接回報按鍵事件的硬體，例如 MAKCU）
        for vk_code, label in MOUSE_VK_BIND_OPTIONS:
            action = QAction(f"Bind {label}", self)
            action.triggered.connect(lambda checked=False, code=vk_code: self._bindDirectVk(code))
            menu.addAction(action)

        menu.addSeparator()
        clearAction = QAction(t("key_clear"), self)
        clearAction.triggered.connect(self._clearBinding)
        menu.addAction(clearAction)
        menu.exec(self.mapToGlobal(pos))

    def _bindDirectVk(self, vk_code: int):
        """直接綁定指定 VK（例如滑鼠按鍵）"""
        self._vkCode = int(vk_code)
        self._updateText()
        if self._listening:
            self._stopListening()
        self.keyBound.emit(self._vkCode)

    def _clearBinding(self):
        """清除按鍵綁定"""
        self._vkCode = 0
        self._updateText()
        if self._listening:
            self._stopListening()
        else:
            self._gamepadTimer.stop()
        self.keyBound.emit(0)

    def refreshText(self):
        """刷新按鈕文字（用於語言切換）"""
        if not self._listening:
            self._updateText()


    def _pollGamepad(self):
        """輪詢全局按鍵與手柄（由 QTimer 觸發）"""
        if not self._listening:
            self._gamepadTimer.stop()
            return

        import win32api

        # 1. 輪詢系統全局按鍵 (包含滑鼠與鍵盤)
        for i in range(1, 255):
            is_down = (win32api.GetAsyncKeyState(i) & 0x8000) != 0
            if is_down:
                if i not in self._initial_keys:
                    # 偵測到新按下的按鍵
                    self._vkCode = i
                    self.setText(vk_to_name(i))
                    self.keyBound.emit(i)
                    self._stopListening()
                    return
            else:
                # 按鍵釋放後，從黑名單移除
                self._initial_keys.discard(i)

        # 2. 輪詢手柄
        gp_vk = poll_pressed_gamepad_button()
        if gp_vk:
            self._vkCode = gp_vk
            self.setText(vk_to_name(gp_vk))
            self.keyBound.emit(gp_vk)
            self._stopListening()

def _find_makcu_port(preferred: str = "") -> str | None:
    """The first port an automatic connect would try: ``preferred`` (if it exists), then a physical MAKCU
    (USB VID:PID / CH343), then a software-created virtual COM port such as the one the MAKCU Toolkit offers
    in Forwarding mode. Any COM number works, COM10 and above included."""
    try:
        from win_utils.makcu_mouse import list_makcu_candidates
        candidates = list_makcu_candidates(preferred)
        return candidates[0].device if candidates else None
    except Exception:
        return None


def _note_makcu_port(config, port: str) -> None:
    if config is not None and port:
        config.makcu_com_port = port


class _MakcuConnectWorker(QThread):
    """Runs connect_makcu() off the GUI thread.

    connect_makcu() internally never holds its own lock across a sleep, so
    it's already safe to call from a background thread — the problem was
    purely that both call sites (the manual "Connect MAKCU" button and the
    startup auto-connect in _loadMakcuConnFromConfig, which main.py runs
    before the window is even shown) invoked it synchronously ON the GUI/
    main thread, freezing the whole UI for however long the connect
    sequence's internal sleeps take.
    """

    finishedResult = pyqtSignal(bool)  # ok
    portFound = pyqtSignal(str)  # auto mode: the port it is about to try
    scanned = pyqtSignal(str)    # auto mode: the candidate ports found ('' = nothing), comma separated

    def __init__(self, port: str | None, baud: int, parent=None, udp=None, skip_ports: str = "",
                 preferred: str = ""):
        super().__init__(parent)
        self._port = port  # None = auto mode: probe the physical and the virtual (Forwarding) ports
        self._skip_ports = skip_ports  # auto mode: the candidate set that already failed
        self._preferred = preferred
        self._baud = baud
        self._udp = udp  # (host, port) for a UDP connection, else None

    def run(self) -> None:
        try:
            from win_utils.makcu_mouse import (
                connect_makcu, connect_makcu_auto, connect_makcu_udp, list_makcu_candidates)
            if self._udp:
                ok = connect_makcu_udp(*self._udp)
            elif self._port is None:
                # The port scan and every probe run here, not on the GUI thread.
                candidates = [c.device for c in list_makcu_candidates(self._preferred)]
                signature = ",".join(candidates)
                self.scanned.emit(signature)
                if not candidates or signature == self._skip_ports:
                    self.finishedResult.emit(False)
                    return
                self.portFound.emit(candidates[0])
                ok = connect_makcu_auto(self._preferred)
            else:
                ok = connect_makcu(self._port, self._baud)
        except Exception:
            ok = False
        self.finishedResult.emit(ok)


class KeysPage(BasePage):
    """Hardware Output page — keybinds, MAKCU connection + keys"""

    def __init__(self, parent=None):
        super().__init__("tab_hardware_output", parent)
        self._config = None
        self._isMakcuConnected = False
        self._makcuConnectWorker: _MakcuConnectWorker | None = None
        self._makcuAutoFailedSet = ""    # background retry: this candidate set failed; skip it for 30 s / until it changes
        self._makcuAutoTryingSet = ""
        self._makcuAutoFailedAt = 0.0
        self._makcuAutoNextScanAt = 0.0   # background retry: no scan before this time (an empty scan backs off)
        self._makcuLinkShown = ""         # the connection path the status label was last drawn for
        self._makcuConnectManual = False  # the connect in flight was asked for by the user (report a failure)
        self._view = 'keys'                   # 'keys' | 'mouse' (segmented tab at the top of the page)
        self._wanted: dict = {}               # group -> visibility its own rules want (before the tab gate)
        self._initWidgets()
        self.mouseView = MouseProfileView(self.scrollWidget, self)
        self._initLayout()
        self._connectSignals()
        self._markAdvancedCards()
        self.addAdvancedSwitch()

        # Aim-status poll timer (50 ms)
        self._aimStatusTimer = QTimer(self)
        self._aimStatusTimer.setInterval(50)
        self._aimStatusTimer.timeout.connect(self._updateMakcuAimStatus)
        self._aimStatusTimer.start()

        # Connects a MAKCU plugged in after startup, whichever page is open.
        # Once connected, makcu_mouse's own watchdog handles unplug/replug.
        self._makcuAutoRetryTimer = QTimer(self)
        self._makcuAutoRetryTimer.setInterval(3000)
        self._makcuAutoRetryTimer.timeout.connect(self._onMakcuAutoRetryTick)
        self._makcuAutoRetryTimer.start()

    def setConfig(self, config):
        """設定 Config 實例並載入值 — full load, including the port scan and
        the one-time MAKCU auto-connect."""
        self._config = config
        self._loadFromConfig()
        self._loadMakcuConnFromConfig()
        self._updateMakcuVisibility()
        self.mouseView.load(config, force=True)

    def refreshFromConfig(self):
        """Light re-sync for the 1 s window tick: widgets only — no port
        scan, no connect, no Config writes."""
        if not self._config:
            return
        self._loadFromConfig()
        self._showMakcuConnSettings()
        self._updateMakcuConnectionStatus()
        self.mouseView.load(self._config)
        self._updateMakcuVisibility()

    def showEvent(self, event):
        """Re-check MAKCU visibility whenever this tab is navigated to."""
        super().showEvent(event)
        self._updateMakcuVisibility()

    # ──────────────────────────────────────────────
    # MAKCU visibility helper
    # ──────────────────────────────────────────────

    def _keysGroups(self):
        return (self.keyConflictCard, self.aimKeysGroup, self.fireKeysGroup, self.makcuConnGroup, self.makcuKeysGroup,
                self.remoteBtnGroup)

    def _setGroupVisible(self, widget, visible: bool):
        """Keys & HW groups keep their own visibility rules; the tab only gates them (the wanted state is remembered)."""
        self._wanted[widget] = bool(visible)
        widget.setVisible(bool(visible) and self._view == 'keys')

    def _applyView(self):
        keys = self._view == 'keys'
        for w in self._keysGroups():
            w.setVisible(self._wanted.get(w, w not in (self.keyConflictCard, self.makcuConnGroup, self.makcuKeysGroup,
                                                       self.remoteBtnGroup)) and keys)
        self.mouseView.group.setVisible(not keys)

    def _onViewChanged(self, key):
        self._view = 'mouse' if key == 'mouse' else 'keys'
        self._applyView()

    def _updateMakcuVisibility(self):
        is_makcu = getattr(self._config, 'mouse_move_method', '') == 'makcu' if self._config else False
        # Aim key cards 1–3 hidden in MAKCU mode; toggle key always visible
        for card in (self.aimKey1Card, self.aimKey2Card, self.aimKey3Card):
            card.setVisible(not is_makcu)
        # Fire keys group hidden in MAKCU mode — unless hotkeys are read
        # through the MAKCU, which makes any key bindable again.
        device_hotkeys = bool(getattr(self._config, 'makcu_device_hotkeys', False)) if self._config else False
        self._setGroupVisible(self.fireKeysGroup, not is_makcu or device_hotkeys)
        # MAKCU connection + keys groups visible only in MAKCU mode
        self._setGroupVisible(self.makcuConnGroup, is_makcu)
        self._setGroupVisible(self.makcuKeysGroup, is_makcu)
        # Remote mouse buttons arrive over the ViGEm Network connection, so the group only exists with that
        # mouse method (hidden otherwise, the saved choices are kept); the button picker needs the switch on.
        is_vigem_net = getattr(self._config, 'mouse_move_method', '') == 'vigem_network' if self._config else False
        self._setGroupVisible(self.remoteBtnGroup, is_vigem_net)
        self.remoteAimButtonCard.setVisible(bool(getattr(self._config, 'remote_btn_enabled', False)) if self._config else False)
        # Switching mode changes which slots are reachable, so re-run the
        # conflict scan against the newly-active set.
        self._checkKeyConflicts()

    # ──────────────────────────────────────────────
    # Widget init
    # ──────────────────────────────────────────────

    def _initWidgets(self):
        """初始化所有控制項"""

        # === Hotkey conflict warning (hidden unless two bindable slots
        # currently share the same non-zero VK code) ===
        self.keyConflictCard = SettingCard(
            FluentIcon.INFO,
            t("key_conflict_title", "Key Conflict"),
            " ",  # non-empty so contentLabel is created visible/sized; real text set by _checkKeyConflicts()
            self.scrollWidget
        )
        self.keyConflictCard.contentLabel.setWordWrap(True)
        self._setGroupVisible(self.keyConflictCard, False)

        # === 瞄準按鍵 ===
        self.aimKeysGroup = SettingCardGroup(t("aim_activation", "Aim Activation"), self.scrollWidget)

        self.alwaysAimCard = SwitchSettingCard(
            FluentIcon.FINGERPRINT,
            t("always_aim"),
            "",
            parent=self.aimKeysGroup
        )

        # 瞄準鍵 1
        self.aimKey1Btn = KeyBindButton()
        self.aimKey1Card = SettingCard(
            FluentIcon.FINGERPRINT,
            t("aim_key_1"),
            "",
            self.aimKeysGroup
        )
        self.aimKey1Card.hBoxLayout.addWidget(self.aimKey1Btn, 0, Qt.AlignmentFlag.AlignRight)
        self.aimKey1Card.hBoxLayout.addSpacing(16)

        # 瞄準鍵 2
        self.aimKey2Btn = KeyBindButton()
        self.aimKey2Card = SettingCard(
            FluentIcon.FINGERPRINT,
            t("aim_key_2"),
            "",
            self.aimKeysGroup
        )
        self.aimKey2Card.hBoxLayout.addWidget(self.aimKey2Btn, 0, Qt.AlignmentFlag.AlignRight)
        self.aimKey2Card.hBoxLayout.addSpacing(16)

        # 瞄準鍵 3
        self.aimKey3Btn = KeyBindButton()
        self.aimKey3Card = SettingCard(
            FluentIcon.FINGERPRINT,
            t("aim_key_3"),
            "",
            self.aimKeysGroup
        )
        self.aimKey3Card.hBoxLayout.addWidget(self.aimKey3Btn, 0, Qt.AlignmentFlag.AlignRight)
        self.aimKey3Card.hBoxLayout.addSpacing(16)

        # 切換鍵 (always visible)
        self.toggleKeyBtn = KeyBindButton()
        self.toggleKeyCard = SettingCard(
            FluentIcon.POWER_BUTTON,
            t("toggle_key"),
            t("toggle_aim"),
            self.aimKeysGroup
        )
        self.toggleKeyCard.hBoxLayout.addWidget(self.toggleKeyBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.toggleKeyCard.hBoxLayout.addSpacing(16)

        # === 自動射擊按鍵 ===
        self.fireKeysGroup = SettingCardGroup(t("auto_fire_keys_group", "Auto-Fire Keys"), self.scrollWidget)

        # 自動射擊鍵 1
        self.fireKey1Btn = KeyBindButton()
        self.fireKey1Card = SettingCard(
            FluentIcon.RINGER,
            t("auto_fire_key_1"),
            "",
            self.fireKeysGroup
        )
        self.fireKey1Card.hBoxLayout.addWidget(self.fireKey1Btn, 0, Qt.AlignmentFlag.AlignRight)
        self.fireKey1Card.hBoxLayout.addSpacing(16)

        # 自動射擊鍵 2
        self.fireKey2Btn = KeyBindButton()
        self.fireKey2Card = SettingCard(
            FluentIcon.RINGER,
            t("auto_fire_key_2"),
            "",
            self.fireKeysGroup
        )
        self.fireKey2Card.hBoxLayout.addWidget(self.fireKey2Btn, 0, Qt.AlignmentFlag.AlignRight)
        self.fireKey2Card.hBoxLayout.addSpacing(16)

        # === MAKCU Connection (shown only when mouse_move_method == "makcu") ===
        self.makcuConnGroup = SettingCardGroup(t("makcu_connection_group", "MAKCU Connection"), self.scrollWidget)

        self.makcuTransportCombo = ComboBox()
        self.makcuTransportCombo.setMinimumWidth(150)
        for label, _ in _MAKCU_TRANSPORT_OPTIONS:
            self.makcuTransportCombo.addItem(label)
        self.makcuTransportCard = SettingCard(
            FluentIcon.CONNECT,
            t("makcu_transport", "Connection Type"),
            t("makcu_transport_desc", "UDP needs a MAKXD on Ethernet/Wi-Fi with plaintext UDP (encrypted UDP is not supported)"),
            self.makcuConnGroup
        )
        self.makcuTransportCard.hBoxLayout.addWidget(self.makcuTransportCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuTransportCard.hBoxLayout.addSpacing(16)

        self.makcuUdpHostEdit = LineEdit()
        self.makcuUdpHostEdit.setPlaceholderText("192.168.1.50")
        self.makcuUdpHostEdit.setMinimumWidth(150)
        self.makcuUdpPortEdit = LineEdit()
        self.makcuUdpPortEdit.setPlaceholderText("8080")
        self.makcuUdpPortEdit.setFixedWidth(80)
        self.makcuUdpCard = SettingCard(
            FluentIcon.GLOBE,
            t("makcu_udp_address", "Device Address"),
            t("makcu_udp_address_desc", "IP address and UDP port of the MAKXD"),
            self.makcuConnGroup
        )
        self.makcuUdpCard.hBoxLayout.addWidget(self.makcuUdpHostEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuUdpCard.hBoxLayout.addWidget(self.makcuUdpPortEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuUdpCard.hBoxLayout.addSpacing(16)

        # COM port selector + refresh button
        self.makcuComPortCombo = ComboBox()
        self.makcuComPortCombo.setMinimumWidth(120)
        self.makcuComPortCombo.addItem(t("no_com_port", "No COM Port"))
        self._refreshMakcuComPorts()

        self.makcuComRefreshBtn = PushButton(t("refresh", "Refresh"))
        self.makcuComRefreshBtn.setFixedWidth(80)

        self.makcuComPortCard = SettingCard(
            FluentIcon.CONNECT,
            t("makcu_com_port", "COM Port"),
            "",
            self.makcuConnGroup
        )
        self.makcuComPortCard.hBoxLayout.addWidget(self.makcuComPortCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuComPortCard.hBoxLayout.addWidget(self.makcuComRefreshBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuComPortCard.hBoxLayout.addSpacing(16)

        # Baud rate
        self.makcuBaudCombo = ComboBox()
        self.makcuBaudCombo.addItems(["115200", "460800", "1000000", "2000000", "4000000"])
        self.makcuBaudCombo.setMinimumWidth(120)
        self.makcuBaudCard = SettingCard(
            FluentIcon.SPEED_HIGH,
            t("arduino_baud_rate", "Baud Rate"),
            "",
            self.makcuConnGroup
        )
        self.makcuBaudCard.hBoxLayout.addWidget(self.makcuBaudCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuBaudCard.hBoxLayout.addSpacing(16)

        # Connection status label
        self.makcuConnectionLabel = BodyLabel(t("disconnected", "Disconnected"))
        self.makcuConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
        self.makcuConnectionCard = SettingCard(
            FluentIcon.WIFI,
            t("connected", "Connected") + " / " + t("disconnected", "Disconnected"),
            "",
            self.makcuConnGroup
        )
        self.makcuConnectionCard.hBoxLayout.addWidget(self.makcuConnectionLabel, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuConnectionCard.hBoxLayout.addSpacing(16)

        # Connect / Disconnect button
        self.makcuConnectBtn = PushButton(t("makcu_connect", "Connect MAKCU"))
        self.makcuConnectBtn.setFixedWidth(160)
        self.makcuConnectBtnCard = SettingCard(
            FluentIcon.LINK,
            t("makcu_connect", "Connect MAKCU"),
            t("makcu_connect_desc", "Pick a COM port, or leave it on No COM Port to auto-detect (physical or Toolkit virtual port)"),
            self.makcuConnGroup
        )
        self.makcuConnectBtnCard.hBoxLayout.addWidget(self.makcuConnectBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuConnectBtnCard.hBoxLayout.addSpacing(16)

        # Aim status label
        self.makcuAimStatusLabel = BodyLabel("—")
        self.makcuAimStatusLabel.setStyleSheet("font-weight: bold;")
        self.makcuAimStatusCard = SettingCard(
            FluentIcon.FINGERPRINT,
            t("aim_status", "Aim Status"),
            "",
            self.makcuConnGroup
        )
        self.makcuAimStatusCard.hBoxLayout.addWidget(self.makcuAimStatusLabel, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuAimStatusCard.hBoxLayout.addSpacing(16)

        # === MAKCU Keys (shown only when mouse_move_method == "makcu") ===
        self.makcuKeysGroup = SettingCardGroup(t("makcu_keys_group", "MAKCU Keys"), self.scrollWidget)

        # Inference key (AimKeys[0])
        self.makcuInferenceCombo = ComboBox()
        self.makcuInferenceCombo.setMinimumWidth(110)
        for label, _ in _MAKCU_BTN_OPTIONS:
            self.makcuInferenceCombo.addItem(label)
        self.makcuInferenceCard = SettingCard(
            FluentIcon.FINGERPRINT,
            t("makcu_key_inference", "Detection Button"),
            t("makcu_key_inference_desc", "Hold this mouse button to run detection"),
            self.makcuKeysGroup
        )
        self.makcuInferenceCard.hBoxLayout.addWidget(self.makcuInferenceCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuInferenceCard.hBoxLayout.addSpacing(16)

        # Auto Aim Key (makcu_aim_button) — which mouse button activates aim
        self.makcuTriggerCombo = ComboBox()
        self.makcuTriggerCombo.setMinimumWidth(110)
        for label, _ in _MAKCU_TRIGGER_OPTIONS:
            self.makcuTriggerCombo.addItem(label)
        self.makcuTriggerCard = SettingCard(
            FluentIcon.FINGERPRINT,
            t("makcu_aim_trigger_key", "Aim Trigger Button"),
            t("makcu_aim_trigger_key_desc", "Mouse button that activates aiming"),
            self.makcuKeysGroup
        )
        self.makcuTriggerCard.hBoxLayout.addWidget(self.makcuTriggerCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuTriggerCard.hBoxLayout.addSpacing(16)

        # Auto Aim Mode (makcu_aim_mode) — hold or toggle
        _AIM_MODE_OPTIONS = [
            (t("aim_mode_hold", "Hold"), "hold"),
            (t("aim_mode_toggle", "Toggle"), "toggle"),
        ]
        self._AIM_MODE_OPTIONS = _AIM_MODE_OPTIONS
        self.makcuAimModeCombo = ComboBox()
        self.makcuAimModeCombo.setMinimumWidth(110)
        for label, _ in _AIM_MODE_OPTIONS:
            self.makcuAimModeCombo.addItem(label)
        self.makcuAimModeCard = SettingCard(
            FluentIcon.ROTATE,
            t("makcu_aim_mode", "Aim Mode"),
            t("makcu_aim_mode_desc", "Hold: aim while button held  |  Toggle: click to toggle aim on/off"),
            self.makcuKeysGroup
        )
        self.makcuAimModeCard.hBoxLayout.addWidget(self.makcuAimModeCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuAimModeCard.hBoxLayout.addSpacing(16)

        # Disengage delay — how long aim stays active after releasing the aim button
        self.makcuDisengageDelayCard = SliderDoubleSpinCard(
            FluentIcon.HISTORY,
            t("makcu_disengage_delay", "Disengage Delay"),
            0.0, 20.0,
            decimals=1,
            step=0.1,
            suffix="s",
            description=t("makcu_disengage_delay_desc", "Keep aiming after releasing the aim button (0 = off)"),
            parent=self.makcuKeysGroup
        )

        # Always Aim Button (makcu_always_aim_button) — optional side-button
        # activation of Always Aim, independent of the plain checkbox above.
        self.makcuAlwaysAimButtonCombo = ComboBox()
        self.makcuAlwaysAimButtonCombo.setMinimumWidth(110)
        for label, _ in _MAKCU_ALWAYS_AIM_OPTIONS:
            self.makcuAlwaysAimButtonCombo.addItem(label)
        self.makcuAlwaysAimButtonCard = SettingCard(
            FluentIcon.FINGERPRINT,
            t("makcu_always_aim_button", "Always Aim Button"),
            t("makcu_always_aim_button_desc", "Optional side mouse button that activates Always Aim"),
            self.makcuKeysGroup
        )
        self.makcuAlwaysAimButtonCard.hBoxLayout.addWidget(self.makcuAlwaysAimButtonCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuAlwaysAimButtonCard.hBoxLayout.addSpacing(16)

        # Always Aim Mode (makcu_always_aim_mode) — hold or toggle, reuses
        # the same hold/toggle option list as Aim Mode above.
        self.makcuAlwaysAimModeCombo = ComboBox()
        self.makcuAlwaysAimModeCombo.setMinimumWidth(110)
        for label, _ in _AIM_MODE_OPTIONS:
            self.makcuAlwaysAimModeCombo.addItem(label)
        self.makcuAlwaysAimModeCard = SettingCard(
            FluentIcon.ROTATE,
            t("makcu_always_aim_mode", "Always Aim Mode"),
            t("makcu_always_aim_mode_desc", "Hold: always-aim while button held  |  Toggle: click to toggle always-aim on/off"),
            self.makcuKeysGroup
        )
        self.makcuAlwaysAimModeCard.hBoxLayout.addWidget(self.makcuAlwaysAimModeCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.makcuAlwaysAimModeCard.hBoxLayout.addSpacing(16)

        self.makcuDeviceHotkeysCard = SwitchSettingCard(
            FluentIcon.GAME,
            t("makcu_device_hotkeys", "Read Hotkeys Through MAKCU"),
            t("makcu_device_hotkeys_desc", "Aim, toggle and auto-fire keys also react to the MAKCU's mouse/keyboard (for 2-PC setups; keyboard keys need V4/MAKXD firmware)"),
            parent=self.makcuKeysGroup
        )
        self.makcuMoveLockCard = SwitchSettingCard(
            FluentIcon.PIN,
            t("makcu_lock_physical_move", "Lock Physical Mouse While Aiming"),
            t("makcu_lock_physical_move_desc", "Block your own mouse movement while a target is locked; released automatically if aiming stalls"),
            parent=self.makcuKeysGroup
        )
        self.makcuSpreadEnableCard = SwitchSettingCard(
            FluentIcon.SETTING,
            t("makcu_mouse_spread_enable", "Override Firmware Mouse Spread"),
            t("makcu_mouse_spread_enable_desc", "Apply the firmware's own mouse spread live (V4/MAKXD only; not saved to the device)"),
            parent=self.makcuKeysGroup
        )
        self.makcuSpreadCard = SliderSpinCard(
            FluentIcon.SPEED_OFF,
            t("makcu_mouse_spread", "Firmware Mouse Spread"),
            0, 100,
            suffix="%",
            description="",
            parent=self.makcuKeysGroup
        )
        self._makcuSpreadTimer = QTimer(self)
        self._makcuSpreadTimer.setSingleShot(True)
        self._makcuSpreadTimer.setInterval(300)
        self._makcuSpreadTimer.timeout.connect(self._applyMakcuFeatures)

    # ──────────────────────────────────────────────
    # Layout
    # ──────────────────────────────────────────────

    def _initLayout(self):
        """排版所有控制項"""
        # Segmented tab: "Keys & HW" (every group below) | "Mouse Profile" (core/mouse_profile.py).
        self.viewSwitchRow = QFrame(self.scrollWidget)
        _row = QHBoxLayout(self.viewSwitchRow)
        _row.setContentsMargins(0, 0, 0, 4)
        self.viewSegment = SegmentedWidget(self.viewSwitchRow)
        self.viewSegment.addItem(routeKey='keys', text=t("mp_tab_keys", "Keys & HW").replace("&", "&&"))
        self.viewSegment.addItem(routeKey='mouse', text=t("mp_tab_mouse", "Mouse Profile"))
        self.viewSegment.setCurrentItem('keys')
        _row.addWidget(self.viewSegment, 0, Qt.AlignmentFlag.AlignLeft)
        _row.addStretch(1)
        self.addContent(self.viewSwitchRow)

        self.addContent(self.keyConflictCard)

        # 瞄準按鍵
        self.aimKeysGroup.addSettingCard(self.alwaysAimCard)
        self.aimKeysGroup.addSettingCard(self.aimKey1Card)
        self.aimKeysGroup.addSettingCard(self.aimKey2Card)
        self.aimKeysGroup.addSettingCard(self.aimKey3Card)
        self.aimKeysGroup.addSettingCard(self.toggleKeyCard)
        self.addContent(self.aimKeysGroup)

        # 自動射擊按鍵
        self.fireKeysGroup.addSettingCard(self.fireKey1Card)
        self.fireKeysGroup.addSettingCard(self.fireKey2Card)
        self.addContent(self.fireKeysGroup)

        # MAKCU Connection group (hidden by default until setConfig runs)
        self.makcuConnGroup.addSettingCard(self.makcuTransportCard)
        self.makcuConnGroup.addSettingCard(self.makcuUdpCard)
        self.makcuConnGroup.addSettingCard(self.makcuComPortCard)
        self.makcuConnGroup.addSettingCard(self.makcuBaudCard)
        self.makcuConnGroup.addSettingCard(self.makcuConnectionCard)
        self.makcuConnGroup.addSettingCard(self.makcuConnectBtnCard)
        self.makcuConnGroup.addSettingCard(self.makcuAimStatusCard)
        self.addContent(self.makcuConnGroup)
        self._setGroupVisible(self.makcuConnGroup, False)

        # MAKCU Keys (hidden by default until setConfig runs)
        self.makcuKeysGroup.addSettingCard(self.makcuInferenceCard)
        self.makcuKeysGroup.addSettingCard(self.makcuTriggerCard)
        self.makcuKeysGroup.addSettingCard(self.makcuAimModeCard)
        self.makcuKeysGroup.addSettingCard(self.makcuDisengageDelayCard)
        self.makcuKeysGroup.addSettingCard(self.makcuAlwaysAimButtonCard)
        self.makcuKeysGroup.addSettingCard(self.makcuAlwaysAimModeCard)
        self.makcuKeysGroup.addSettingCard(self.makcuDeviceHotkeysCard)
        self.makcuKeysGroup.addSettingCard(self.makcuMoveLockCard)
        self.makcuKeysGroup.addSettingCard(self.makcuSpreadEnableCard)
        self.makcuKeysGroup.addSettingCard(self.makcuSpreadCard)
        self.addContent(self.makcuKeysGroup)

        # Remote mouse buttons (pushed by GamepadEnhancer on the ViGEm Network connection) — always visible
        self.remoteBtnGroup = SettingCardGroup(t("remote_btn_group", "Remote Mouse Buttons"), self.scrollWidget)
        self.remoteBtnEnableCard = SwitchSettingCard(
            FluentIcon.WIFI,
            t("remote_btn_enable", "Receive Remote Mouse Buttons"),
            t("remote_btn_enable_desc", "Get the GamepadEnhancer PC's mouse buttons over the ViGEm Network connection (same address and token); holding the chosen button engages aim"),
            parent=self.remoteBtnGroup
        )
        self.remoteAimButtonCombo = ComboBox()
        self.remoteAimButtonCombo.setMinimumWidth(140)
        self._remoteAimButtons = ["off", "lmb", "rmb", "mmb", "side1", "side2"]
        for _name in ("Off", "Left (LMB)", "Right (RMB)", "Middle (MMB)", "Side 1", "Side 2"):
            self.remoteAimButtonCombo.addItem(_name)
        self.remoteAimButtonCard = SettingCard(
            FluentIcon.PLAY,
            t("remote_aim_button", "Remote Aim Button"),
            t("remote_aim_button_desc", "Remote mouse button that activates aiming"),
            self.remoteBtnGroup
        )
        self.remoteAimButtonCard.hBoxLayout.addWidget(self.remoteAimButtonCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.remoteAimButtonCard.hBoxLayout.addSpacing(16)
        for _c in (self.remoteBtnEnableCard, self.remoteAimButtonCard):
            self.remoteBtnGroup.addSettingCard(_c)
        self.addContent(self.remoteBtnGroup)
        self.remoteBtnEnableCard.checkedChanged.connect(self._onRemoteBtnEnabled)
        self.remoteAimButtonCombo.currentIndexChanged.connect(self._onRemoteAimButtonChanged)
        self._setGroupVisible(self.makcuKeysGroup, False)

        # Mouse Profile tab (hidden until the tab is selected)
        self.addContent(self.mouseView.group)
        self.mouseView.group.setVisible(False)

        self.scrollLayout.addStretch(1)

    # ──────────────────────────────────────────────
    # Signal connections
    # ──────────────────────────────────────────────

    def _markAdvancedCards(self):
        """Fine-tuning cards that only show with the global "Show advanced settings" switch
        (components/advanced.py). Their values are never touched; the page's own visibility
        rules keep working underneath."""
        self.markAdvancedAttrs(*"""
makcuBaudCard makcuDeviceHotkeysCard makcuMoveLockCard makcuSpreadEnableCard makcuSpreadCard
            """.split())

    def _connectSignals(self):
        """連接信號"""
        self.viewSegment.currentItemChanged.connect(self._onViewChanged)
        self.alwaysAimCard.checkedChanged.connect(self._onAlwaysAimChanged)
        self.aimKey1Btn.keyBound.connect(lambda vk: self._onAimKeyChanged(0, vk))
        self.aimKey2Btn.keyBound.connect(lambda vk: self._onAimKeyChanged(1, vk))
        self.aimKey3Btn.keyBound.connect(lambda vk: self._onAimKeyChanged(2, vk))
        self.toggleKeyBtn.keyBound.connect(self._onToggleKeyChanged)
        self.fireKey1Btn.keyBound.connect(self._onFireKey1Changed)
        self.fireKey2Btn.keyBound.connect(self._onFireKey2Changed)

        self.makcuComPortCombo.currentTextChanged.connect(self._onMakcuComPortChanged)
        self.makcuComRefreshBtn.clicked.connect(self._refreshMakcuComPorts)
        self.makcuBaudCombo.currentTextChanged.connect(self._onMakcuBaudChanged)
        self.makcuConnectBtn.clicked.connect(self._onMakcuConnectToggle)

        self.makcuInferenceCombo.currentIndexChanged.connect(self._onMakcuInferenceKeyChanged)
        self.makcuTriggerCombo.currentIndexChanged.connect(self._onMakcuTriggerKeyChanged)
        self.makcuAimModeCombo.currentIndexChanged.connect(self._onMakcuAimModeChanged)
        self.makcuDisengageDelayCard.valueChanged.connect(self._onMakcuDisengageDelayChanged)
        self.makcuAlwaysAimButtonCombo.currentIndexChanged.connect(self._onMakcuAlwaysAimButtonChanged)
        self.makcuAlwaysAimModeCombo.currentIndexChanged.connect(self._onMakcuAlwaysAimModeChanged)
        self.makcuTransportCombo.currentIndexChanged.connect(self._onMakcuTransportChanged)
        self.makcuUdpHostEdit.editingFinished.connect(self._onMakcuUdpAddressChanged)
        self.makcuUdpPortEdit.editingFinished.connect(self._onMakcuUdpAddressChanged)
        self.makcuDeviceHotkeysCard.checkedChanged.connect(
            lambda v: self._onMakcuFeatureToggled('makcu_device_hotkeys', v))
        self.makcuMoveLockCard.checkedChanged.connect(
            lambda v: self._onMakcuFeatureToggled('makcu_lock_physical_move', v))
        self.makcuSpreadEnableCard.checkedChanged.connect(
            lambda v: self._onMakcuFeatureToggled('makcu_mouse_spread_enabled', v))
        self.makcuSpreadCard.valueChanged.connect(self._onMakcuSpreadChanged)

    # ──────────────────────────────────────────────
    # Config load
    # ──────────────────────────────────────────────

    def _loadFromConfig(self):
        """從 Config 載入值"""
        if not self._config:
            return

        self.alwaysAimCard.setChecked(bool(getattr(self._config, 'always_aim', False)))

        # 瞄準鍵
        if len(self._config.AimKeys) >= 1:
            self.aimKey1Btn.setVkCode(self._config.AimKeys[0])
        if len(self._config.AimKeys) >= 2:
            self.aimKey2Btn.setVkCode(self._config.AimKeys[1])
        if len(self._config.AimKeys) >= 3:
            self.aimKey3Btn.setVkCode(self._config.AimKeys[2])

        # 切換鍵
        self.toggleKeyBtn.setVkCode(self._config.aim_toggle_key)

        # 自動射擊鍵
        self.fireKey1Btn.setVkCode(self._config.auto_fire_key)
        self.fireKey2Btn.setVkCode(self._config.auto_fire_key2)

        # MAKCU Keys
        self._loadMakcuCombos()

    def _loadMakcuCombos(self):
        """Load MAKCU-specific combo boxes from config."""
        if not self._config:
            return

        # Inference key (AimKeys[0])
        aim0 = self._config.AimKeys[0] if len(self._config.AimKeys) >= 1 else 0x01
        for i, (_, vk) in enumerate(_MAKCU_BTN_OPTIONS):
            if vk == aim0:
                self.makcuInferenceCombo.blockSignals(True)
                self.makcuInferenceCombo.setCurrentIndex(i)
                self.makcuInferenceCombo.blockSignals(False)
                break

        # Auto Aim Key (makcu_aim_button)
        trigger = getattr(self._config, 'makcu_aim_button', 'lmb').lower()
        for i, (_, val) in enumerate(_MAKCU_TRIGGER_OPTIONS):
            if val == trigger:
                self.makcuTriggerCombo.blockSignals(True)
                self.makcuTriggerCombo.setCurrentIndex(i)
                self.makcuTriggerCombo.blockSignals(False)
                break

        # Aim Mode (makcu_aim_mode)
        mode = getattr(self._config, 'makcu_aim_mode', 'hold').lower()
        for i, (_, val) in enumerate(self._AIM_MODE_OPTIONS):
            if val == mode:
                self.makcuAimModeCombo.blockSignals(True)
                self.makcuAimModeCombo.setCurrentIndex(i)
                self.makcuAimModeCombo.blockSignals(False)
                break

        # Disengage delay
        delay = float(getattr(self._config, 'makcu_disengage_delay', 0.0) or 0.0)
        self.makcuDisengageDelayCard.setValue(delay)

        # Always Aim Button (makcu_always_aim_button)
        always_aim_btn = getattr(self._config, 'makcu_always_aim_button', 'off').lower()
        for i, (_, val) in enumerate(_MAKCU_ALWAYS_AIM_OPTIONS):
            if val == always_aim_btn:
                self.makcuAlwaysAimButtonCombo.blockSignals(True)
                self.makcuAlwaysAimButtonCombo.setCurrentIndex(i)
                self.makcuAlwaysAimButtonCombo.blockSignals(False)
                break

        # Always Aim Mode (makcu_always_aim_mode)
        always_aim_mode = getattr(self._config, 'makcu_always_aim_mode', 'hold').lower()
        for i, (_, val) in enumerate(self._AIM_MODE_OPTIONS):
            if val == always_aim_mode:
                self.makcuAlwaysAimModeCombo.blockSignals(True)
                self.makcuAlwaysAimModeCombo.setCurrentIndex(i)
                self.makcuAlwaysAimModeCombo.blockSignals(False)
                break

        transport = getattr(self._config, 'makcu_connection', 'serial')
        for i, (_, val) in enumerate(_MAKCU_TRANSPORT_OPTIONS):
            if val == transport:
                self.makcuTransportCombo.blockSignals(True)
                self.makcuTransportCombo.setCurrentIndex(i)
                self.makcuTransportCombo.blockSignals(False)
                break
        if not self.makcuUdpHostEdit.hasFocus():
            self.makcuUdpHostEdit.setText(str(getattr(self._config, 'makcu_udp_host', '') or ''))
        if not self.makcuUdpPortEdit.hasFocus():
            self.makcuUdpPortEdit.setText(str(getattr(self._config, 'makcu_udp_port', 8080)))

        # Remote mouse buttons
        self.remoteBtnEnableCard.blockSignals(True)
        self.remoteBtnEnableCard.setChecked(bool(getattr(self._config, 'remote_btn_enabled', False)))
        self.remoteBtnEnableCard.blockSignals(False)
        _rab = getattr(self._config, 'remote_aim_button', 'rmb')
        if _rab in self._remoteAimButtons:
            self.remoteAimButtonCombo.blockSignals(True)
            self.remoteAimButtonCombo.setCurrentIndex(self._remoteAimButtons.index(_rab))
            self.remoteAimButtonCombo.blockSignals(False)

        for card, attr in ((self.makcuDeviceHotkeysCard, 'makcu_device_hotkeys'),
                           (self.makcuMoveLockCard, 'makcu_lock_physical_move'),
                           (self.makcuSpreadEnableCard, 'makcu_mouse_spread_enabled')):
            card.blockSignals(True)
            card.setChecked(bool(getattr(self._config, attr, False)))
            card.blockSignals(False)
        self.makcuSpreadCard.setValue(int(getattr(self._config, 'makcu_mouse_spread', 0)))

        self._refreshMakcuVisibility()
        self._applyMakcuFeatures()

    def _refreshMakcuVisibility(self):
        """Show/hide MAKCU cards based on always_aim and keep_detecting."""
        if not self._config:
            return
        always_aim = bool(getattr(self._config, 'always_aim', False))
        keep_detecting = bool(getattr(self._config, 'keep_detecting', True))
        # Inference card: hidden when keep_detecting is on (no need to hold a button)
        self.makcuInferenceCard.setVisible(not keep_detecting)
        # Auto Aim Key + Mode + delay: hidden when always_aim is on (aim is always active)
        self.makcuTriggerCard.setVisible(not always_aim)
        self.makcuAimModeCard.setVisible(not always_aim)
        self.makcuDisengageDelayCard.setVisible(not always_aim)
        # Always Aim Button + Mode: hidden when always_aim is on — the plain
        # checkbox already keeps aim always active, so the side-button
        # activation path would have nothing left to add.
        self.makcuAlwaysAimButtonCard.setVisible(not always_aim)
        self.makcuAlwaysAimModeCard.setVisible(not always_aim)
        is_udp = getattr(self._config, 'makcu_connection', 'serial') == 'udp'
        self.makcuUdpCard.setVisible(is_udp)
        self.makcuComPortCard.setVisible(not is_udp)
        self.makcuBaudCard.setVisible(not is_udp)
        self.makcuSpreadCard.setVisible(bool(getattr(self._config, 'makcu_mouse_spread_enabled', False)))
        # always_aim/keep_detecting change which MAKCU slots are relevant —
        # re-run the conflict scan against the newly-active set.
        self._checkKeyConflicts()

    # ──────────────────────────────────────────────
    # Hotkey conflict detection
    # ──────────────────────────────────────────────

    def _collectKeySlotGroups(self):
        """Return (toggle_slot, alt_groups) describing the currently-
        reachable hotkey slots — reachable meaning the same set
        _updateMakcuVisibility()/_refreshMakcuVisibility() actually show,
        so a slot the user can't currently see is never part of a check.

        toggle_slot is (label, vk_or_None) for the always-visible toggle
        key. alt_groups is a list of same-*purpose* slot lists (the 3 Aim
        Keys together, the 2 Auto-Fire keys together — each group is a set
        of OR'd alternatives for one action). Groups are never compared
        against each other: binding an Aim Key and an Auto-Fire key (or,
        in MAKCU mode, the Inference and Auto Aim Key buttons) to the same
        physical button is a common, often intentional "hold one button to
        do both" setup — it's also this app's own shipped default — not a
        conflict. Only two things are: two alternatives *within* the same
        group sharing a VK (a redundant, likely-accidental duplicate that
        wastes a slot), and the edge-triggered toggle key landing on the
        same VK as any hold-based key (pressing it then also registers as
        a "hold" for whatever else has it, and can flip the toggle back off
        mid-hold — a genuine behavioral fight), checked in _checkKeyConflicts()."""
        toggle_slot = (t("toggle_key"), self._config.aim_toggle_key or None) if self._config else (t("toggle_key"), None)
        if not self._config:
            return toggle_slot, []

        is_makcu = getattr(self._config, 'mouse_move_method', '') == 'makcu'
        alt_groups: list = []
        if is_makcu:
            # Mirror _refreshMakcuVisibility()'s exact conditions: a card
            # that's hidden there means the key genuinely has no effect
            # right now, so it shouldn't be reported as conflicting.
            keep_detecting = bool(getattr(self._config, 'keep_detecting', True))
            always_aim = bool(getattr(self._config, 'always_aim', False))
            if not keep_detecting:
                aim0 = self._config.AimKeys[0] if len(self._config.AimKeys) >= 1 else 0
                alt_groups.append([(t("makcu_key_inference", "Detection Button"), aim0 or None)])
            if not always_aim:
                trigger_to_vk = {"lmb": 0x01, "rmb": 0x02, "mmb": 0x04, "off": None}
                trigger = getattr(self._config, 'makcu_aim_button', 'lmb').lower()
                alt_groups.append([(t("makcu_aim_trigger_key", "Aim Trigger Button"), trigger_to_vk.get(trigger))])
                always_aim_btn_to_vk = {"lmb": 0x01, "rmb": 0x02, "mmb": 0x04, "side1": 0x05, "side2": 0x06, "off": None}
                always_aim_btn = getattr(self._config, 'makcu_always_aim_button', 'off').lower()
                alt_groups.append([(t("makcu_always_aim_button", "Always Aim Button"), always_aim_btn_to_vk.get(always_aim_btn))])
            if getattr(self._config, 'makcu_device_hotkeys', False):
                alt_groups.append([
                    (t("auto_fire_key_1"), self._config.auto_fire_key or None),
                    (t("auto_fire_key_2"), self._config.auto_fire_key2 or None),
                ])
        else:
            aim_labels = (t("aim_key_1"), t("aim_key_2"), t("aim_key_3"))
            aim_group = [(label, self._config.AimKeys[i] or None)
                         for i, label in enumerate(aim_labels) if len(self._config.AimKeys) > i]
            if aim_group:
                alt_groups.append(aim_group)
            alt_groups.append([
                (t("auto_fire_key_1"), self._config.auto_fire_key or None),
                (t("auto_fire_key_2"), self._config.auto_fire_key2 or None),
            ])

        return toggle_slot, alt_groups

    def _checkKeyConflicts(self):
        """Scan for the two kinds of hotkey setup that are actually
        confusing in practice (see _collectKeySlotGroups()'s docstring for
        why cross-purpose overlap is deliberately not one of them), and
        show/hide keyConflictCard accordingly."""
        (toggle_label, toggle_vk), alt_groups = self._collectKeySlotGroups()
        bound_to = t("key_conflict_bound_to", "are all bound to")
        messages = []

        # Redundant duplicates within one same-purpose group.
        for group in alt_groups:
            by_vk: dict[int, list[str]] = {}
            for label, vk in group:
                if vk is not None:
                    by_vk.setdefault(vk, []).append(label)
            for vk, labels in by_vk.items():
                if len(labels) > 1:
                    messages.append(f"{' / '.join(labels)} {bound_to} {vk_to_name(vk)}")

        # Toggle key (edge-triggered) landing on the same VK as any
        # hold-based key (from any group, regardless of purpose).
        if toggle_vk is not None:
            colliding = [label for group in alt_groups for label, vk in group if vk == toggle_vk]
            if colliding:
                messages.append(f"{toggle_label} / {' / '.join(colliding)} {bound_to} {vk_to_name(toggle_vk)}")

        if not messages:
            self._setGroupVisible(self.keyConflictCard, False)
            return

        self.keyConflictCard.contentLabel.setText("; ".join(messages))
        self.keyConflictCard.titleLabel.setStyleSheet(f"color: {ThemeColors.WARNING.get()}; font-weight: bold;")
        self._setGroupVisible(self.keyConflictCard, True)

    # ──────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────

    def _onAlwaysAimChanged(self, checked: bool):
        if self._config:
            from core.app_controller import set_always_aim
            set_always_aim(self._config, checked)
        self._refreshMakcuVisibility()

    def _onAimKeyChanged(self, index: int, vk: int):
        if self._config:
            while len(self._config.AimKeys) <= index:
                self._config.AimKeys.append(0)
            self._config.AimKeys[index] = vk
        self._checkKeyConflicts()

    def _onToggleKeyChanged(self, vk: int):
        if self._config:
            self._config.aim_toggle_key = vk
        self._checkKeyConflicts()

    def _onFireKey1Changed(self, vk: int):
        if self._config:
            self._config.auto_fire_key = vk
        self._checkKeyConflicts()

    def _onFireKey2Changed(self, vk: int):
        if self._config:
            self._config.auto_fire_key2 = vk
        self._checkKeyConflicts()

    def _onMakcuInferenceKeyChanged(self, idx: int):
        if self._config and 0 <= idx < len(_MAKCU_BTN_OPTIONS):
            vk = _MAKCU_BTN_OPTIONS[idx][1]
            while len(self._config.AimKeys) < 1:
                self._config.AimKeys.append(0)
            self._config.AimKeys[0] = vk
        self._checkKeyConflicts()

    def _onMakcuTriggerKeyChanged(self, idx: int):
        if self._config and 0 <= idx < len(_MAKCU_TRIGGER_OPTIONS):
            self._config.makcu_aim_button = _MAKCU_TRIGGER_OPTIONS[idx][1]
        self._checkKeyConflicts()

    def _onMakcuAimModeChanged(self, idx: int):
        if self._config and 0 <= idx < len(self._AIM_MODE_OPTIONS):
            self._config.makcu_aim_mode = self._AIM_MODE_OPTIONS[idx][1]

    def _onMakcuDisengageDelayChanged(self, value: float):
        if self._config:
            self._config.makcu_disengage_delay = float(value)

    def _onMakcuAlwaysAimButtonChanged(self, idx: int):
        if self._config and 0 <= idx < len(_MAKCU_ALWAYS_AIM_OPTIONS):
            self._config.makcu_always_aim_button = _MAKCU_ALWAYS_AIM_OPTIONS[idx][1]
        self._checkKeyConflicts()

    def _onMakcuAlwaysAimModeChanged(self, idx: int):
        if self._config and 0 <= idx < len(self._AIM_MODE_OPTIONS):
            self._config.makcu_always_aim_mode = self._AIM_MODE_OPTIONS[idx][1]

    def _loadMakcuConnFromConfig(self):
        """Full load: detect the MAKCU port, show the saved settings, then
        auto-connect once if a device is found (startup / setConfig only —
        never from the 1 s refresh, and never after the user pressed
        Disconnect)."""
        if not self._config:
            return

        # Auto-detect: the saved port first, then a physical MAKCU, then a virtual COM port the MAKCU Toolkit
        # offers in Forwarding mode (the physical port is held by the Toolkit then).
        saved_port = getattr(self._config, 'makcu_com_port', '')
        auto_port = self._findMakcuPort()
        if auto_port:
            self._config.makcu_com_port = auto_port

        self._showMakcuConnSettings()

        if getattr(self._config, 'makcu_user_disconnected', False):
            return

        udp_host = getattr(self._config, 'makcu_udp_host', '')
        try:
            from win_utils.makcu_mouse import is_makcu_connected
            if is_makcu_connected():
                return
            if getattr(self._config, 'makcu_connection', 'serial') == 'udp':
                if udp_host:
                    self._startMakcuConnect(
                        "", 0, udp=(udp_host, int(getattr(self._config, 'makcu_udp_port', 8080))))
            elif auto_port or saved_port:
                # Auto mode (port None): probes every candidate, never hangs on a port another program holds.
                self._startMakcuConnect(None, 4_000_000)
        except Exception:
            pass

    def _showMakcuConnSettings(self):
        """Show the saved COM port and baud rate (widgets only)."""
        if not self._config:
            return
        saved_port = getattr(self._config, 'makcu_com_port', '')
        if saved_port:
            idx = self.makcuComPortCombo.findText(saved_port)
            if idx >= 0 and idx != self.makcuComPortCombo.currentIndex():
                self.makcuComPortCombo.blockSignals(True)
                self.makcuComPortCombo.setCurrentIndex(idx)
                self.makcuComPortCombo.blockSignals(False)

        saved_baud = str(getattr(self._config, 'makcu_baud_rate', 4000000))
        baud_idx = self.makcuBaudCombo.findText(saved_baud)
        if baud_idx >= 0:
            self.makcuBaudCombo.blockSignals(True)
            self.makcuBaudCombo.setCurrentIndex(baud_idx)
            self.makcuBaudCombo.blockSignals(False)
        else:
            four_m_idx = self.makcuBaudCombo.findText("4000000")
            if four_m_idx >= 0:
                self.makcuBaudCombo.blockSignals(True)
                self.makcuBaudCombo.setCurrentIndex(four_m_idx)
                self.makcuBaudCombo.blockSignals(False)

        self._updateMakcuConnectionStatus()

    # ──────────────────────────────────────────────
    # MAKCU connection helpers
    # ──────────────────────────────────────────────

    def _findMakcuPort(self) -> str | None:
        """The port an automatic connect would try first (see _find_makcu_port)."""
        return _find_makcu_port(getattr(self._config, 'makcu_com_port', '') if self._config else "")

    def _refreshMakcuComPorts(self):
        """Refresh MAKCU COM port list and auto-select a detected MAKCU device."""
        try:
            import serial.tools.list_ports
            ports = list(serial.tools.list_ports.comports())
        except Exception:
            ports = []

        current = self.makcuComPortCombo.currentText()
        self.makcuComPortCombo.blockSignals(True)
        self.makcuComPortCombo.clear()
        self.makcuComPortCombo.addItem(t("no_com_port", "No COM Port"))
        for p in ports:
            self.makcuComPortCombo.addItem(p.device)

        # Prefer previously selected port, otherwise auto-detect MAKCU
        auto_port = self._findMakcuPort()
        preferred = current if current and current != t("no_com_port", "No COM Port") else (auto_port or '')
        idx = self.makcuComPortCombo.findText(preferred)
        if idx >= 0:
            self.makcuComPortCombo.setCurrentIndex(idx)
        self.makcuComPortCombo.blockSignals(False)

        if auto_port and self._config:
            self._config.makcu_com_port = auto_port

    def _onMakcuComPortChanged(self, text: str):
        if self._config:
            self._config.makcu_com_port = text

    def _onMakcuBaudChanged(self, text: str):
        if self._config:
            try:
                self._config.makcu_baud_rate = int(text)
            except ValueError:
                pass

    def _onMakcuConnectToggle(self):
        """Connect or disconnect MAKCU."""
        try:
            from win_utils.makcu_mouse import disconnect_makcu, is_makcu_connected
        except ImportError:
            return

        if self._isMakcuConnected or is_makcu_connected():
            disconnect_makcu()
            self._isMakcuConnected = False
            if self._config:
                # Stay disconnected: no auto-connect or background retry
                # until the user connects again.
                self._config.makcu_user_disconnected = True
            self._updateMakcuConnectionStatus()
            return
        if self._config:
            self._config.makcu_user_disconnected = False
        if self._config and getattr(self._config, 'makcu_connection', 'serial') == 'udp':
            self._onMakcuUdpAddressChanged()
            host = getattr(self._config, 'makcu_udp_host', '')
            if host:
                self._startMakcuConnect("", 0, udp=(host, int(getattr(self._config, 'makcu_udp_port', 8080))),
                                        manual=True)
        else:
            port = self.makcuComPortCombo.currentText()
            if not port or port == t("no_com_port", "No COM Port"):
                # Nothing chosen: find a MAKCU on the physical port or a Toolkit virtual COM port.
                self._startMakcuConnect(None, 4_000_000, manual=True)
                return
            try:
                baud = int(self.makcuBaudCombo.currentText())
            except ValueError:
                baud = 4_000_000
            self._startMakcuConnect(port, baud, manual=True)

    def _startMakcuConnect(self, port: "str | None", baud: int, udp=None, manual: bool = False) -> None:
        """Run connect_makcu() on a background thread instead of blocking
        the GUI/main thread — connect_makcu() is already safe to call off
        the GUI thread (it never holds its own lock across a sleep), the
        problem was purely that both call sites here used to invoke it
        synchronously."""
        if self._makcuWorkerBusy():
            return  # a connect attempt is already in flight
        self._makcuConnectManual = manual
        self.makcuConnectBtn.setEnabled(False)
        self.makcuConnectionLabel.setText(t("connecting", "Connecting..."))
        worker = _MakcuConnectWorker(
            port, baud, udp=udp,
            preferred=getattr(self._config, 'makcu_com_port', '') if self._config else "")
        worker.finishedResult.connect(self._onMakcuConnectFinished)
        self._makcuConnectWorker = worker
        _track_worker(worker).start()

    def _makcuWorkerBusy(self) -> bool:
        """A connect/scan thread is running. Tolerates a finished thread that was already deleted (deleteLater)."""
        worker = self._makcuConnectWorker
        if worker is None:
            return False
        try:
            return worker.isRunning()
        except RuntimeError:                       # the C++ object is gone: it finished and was freed
            self._makcuConnectWorker = None
            return False

    def _makcuAutoScanWanted(self) -> bool:
        """The background MAKCU scan costs a port enumeration and a probe every few seconds, so it only runs while its
        result is used: the MAKCU is the mouse method, its buttons/keys are used as hotkeys, or the user is looking
        at this page (to plug one in)."""
        cfg = self._config
        if cfg is None:
            return False
        if getattr(cfg, 'mouse_move_method', '') == 'makcu' or getattr(cfg, 'makcu_device_hotkeys', False):
            return True
        return self.isVisible()

    def _onMakcuConnectFinished(self, ok: bool) -> None:
        self._isMakcuConnected = ok
        self.makcuConnectBtn.setEnabled(True)
        self._updateMakcuConnectionStatus()
        if ok:
            # An automatic connect may have ended on another port than the saved one (a Toolkit virtual port).
            try:
                from win_utils.makcu_mouse import makcu_connection_info
                info = makcu_connection_info()
                if info.get("transport") == "serial" and info.get("port"):
                    _note_makcu_port(self._config, info["port"])
                    self._showMakcuConnSettings()
            except Exception:
                pass
            self._applyMakcuFeatures()
        elif self._makcuConnectManual:
            self._reportMakcuConnectFailure()
        self._makcuConnectManual = False

    def _reportMakcuConnectFailure(self) -> None:
        """Tell the user why a connect they asked for failed (a port the Toolkit holds, nothing found ...)."""
        try:
            from win_utils.makcu_mouse import makcu_last_error
            reason = makcu_last_error()
        except Exception:
            reason = ""
        if reason:
            notify(self, "error", t("makcu_connect_failed", "Could not connect to the MAKCU"), reason)

    def _onMakcuAutoRetryTick(self) -> None:
        """Background retry for a MAKCU that wasn't there at startup.

        Runs every 3 s on any page, but only while: not connected, no
        connect attempt is in flight, the user hasn't pressed Disconnect,
        and makcu_mouse's own reconnect watchdog isn't running (it owns
        reconnects after a first successful connect). The port scan runs in
        the worker thread; nothing on screen changes until a device is
        actually found."""
        cfg = self._config
        if cfg is None or getattr(cfg, 'makcu_user_disconnected', False):
            return
        now = time.monotonic()
        if now < self._makcuAutoNextScanAt or not self._makcuAutoScanWanted():
            return
        # A candidate set that failed gets another try after 30 s (a MAKCU that was still booting, a Toolkit that
        # was still starting), or at once when the set changes (a port appears or disappears) - not every 3 s.
        if self._makcuAutoFailedSet and now - self._makcuAutoFailedAt >= 30.0:
            self._makcuAutoFailedSet = ""
        if self._makcuWorkerBusy():
            return
        try:
            from win_utils.makcu_mouse import is_makcu_connected, is_makcu_watchdog_active
            if is_makcu_connected() or is_makcu_watchdog_active():
                return
        except Exception:
            return
        udp = None
        if getattr(cfg, 'makcu_connection', 'serial') == 'udp':
            host = getattr(cfg, 'makcu_udp_host', '')
            if not host:
                return
            udp = (host, int(getattr(cfg, 'makcu_udp_port', 8080)))
        # No Qt parent and tracked: a finished thread parented to this page was never freed (one per tick, about
        # 100 MB a day), and a worker with no parent is released by the registry once it has finished.
        worker = _MakcuConnectWorker(None, 4_000_000, udp=udp,
                                     skip_ports=self._makcuAutoFailedSet,
                                     preferred=getattr(cfg, 'makcu_com_port', ''))
        worker.scanned.connect(self._onMakcuAutoScanned)
        worker.portFound.connect(self._onMakcuAutoPortFound)
        worker.finishedResult.connect(self._onMakcuAutoConnectFinished)
        self._makcuConnectWorker = worker
        _track_worker(worker).start()

    def _onMakcuAutoScanned(self, signature: str) -> None:
        # The candidate set changed since the failure (a port came or went): try again right away.
        if signature != self._makcuAutoFailedSet:
            self._makcuAutoFailedSet = ""
        self._makcuAutoTryingSet = signature
        if not signature:
            # Nothing to connect to: scanning again in 3 s finds nothing again. While the user watches this page the
            # next tick may look (a MAKCU being plugged in); otherwise wait a good while.
            self._makcuAutoNextScanAt = 0.0 if self.isVisible() else time.monotonic() + 15.0

    def _onMakcuAutoPortFound(self, port: str) -> None:
        self.makcuConnectBtn.setEnabled(False)
        self.makcuConnectionLabel.setText(t("connecting", "Connecting..."))

    def _onMakcuAutoConnectFinished(self, ok: bool) -> None:
        if not ok and self._makcuAutoTryingSet:
            self._makcuAutoFailedSet = self._makcuAutoTryingSet
            self._makcuAutoFailedAt = time.monotonic()
            try:
                from win_utils.makcu_mouse import makcu_last_error
                self.makcuConnectionLabel.setToolTip(makcu_last_error())
            except Exception:
                pass
        self._makcuAutoTryingSet = ""
        # A scan that found nothing changed nothing on screen; don't redraw.
        if ok or not self.makcuConnectBtn.isEnabled():
            self._onMakcuConnectFinished(ok)

    def _onMakcuTransportChanged(self, idx: int):
        if self._config and 0 <= idx < len(_MAKCU_TRANSPORT_OPTIONS):
            self._config.makcu_connection = _MAKCU_TRANSPORT_OPTIONS[idx][1]
            self._refreshMakcuVisibility()

    def _onMakcuUdpAddressChanged(self):
        if not self._config:
            return
        self._config.makcu_udp_host = self.makcuUdpHostEdit.text().strip()
        try:
            port = int(self.makcuUdpPortEdit.text().strip() or 8080)
        except ValueError:
            port = 8080
        self._config.makcu_udp_port = port if 1 <= port <= 65535 else 8080
        self.makcuUdpPortEdit.setText(str(self._config.makcu_udp_port))

    def _onRemoteBtnEnabled(self, checked: bool):
        # The vigem_network client reads this flag live and (un)subscribes on its own.
        if self._config:
            self._config.remote_btn_enabled = bool(checked)
            self._updateMakcuVisibility()

    def _onRemoteAimButtonChanged(self, index: int):
        if self._config and 0 <= index < len(self._remoteAimButtons):
            self._config.remote_aim_button = self._remoteAimButtons[index]

    def _onMakcuFeatureToggled(self, attr: str, checked: bool):
        if self._config:
            setattr(self._config, attr, bool(checked))
            self._updateMakcuVisibility()
            self._refreshMakcuVisibility()
            self._applyMakcuFeatures()

    def _onMakcuSpreadChanged(self, value: int):
        if self._config:
            self._config.makcu_mouse_spread = int(value)
            self._makcuSpreadTimer.start()

    def _applyMakcuFeatures(self):
        """Push device-side features now rather than waiting for the AI
        loop's next sync (which only runs while inference is running)."""
        if not self._config:
            return
        try:
            from win_utils import set_device_hotkeys
            from win_utils.makcu_mouse import makcu_mouse
            use_makcu = getattr(self._config, 'mouse_move_method', '') == 'makcu'
            set_device_hotkeys(use_makcu and bool(getattr(self._config, 'makcu_device_hotkeys', False)))
            if use_makcu and getattr(self._config, 'makcu_mouse_spread_enabled', False):
                makcu_mouse.request_mouse_spread(int(getattr(self._config, 'makcu_mouse_spread', 0)))
            else:
                makcu_mouse.request_mouse_spread(None)
        except Exception:
            pass

    def _updateMakcuConnectionStatus(self):
        """Refresh connection label and connect button text."""
        try:
            from win_utils.makcu_mouse import is_makcu_connected
            connected = is_makcu_connected()
        except Exception:
            connected = False

        self._isMakcuConnected = connected
        if connected:
            text, tip = t("connected", "Connected"), ""
            try:
                from win_utils.makcu_mouse import makcu_connection_info
                info = makcu_connection_info()
                mode = self._makcuModeName(info)
                if mode:
                    text = f"{text} ({mode})"
                tip = info.get("summary", "")
            except Exception:
                pass
            self.makcuConnectionLabel.setText(text)
            self.makcuConnectionLabel.setToolTip(tip)
            self.makcuConnectionLabel.setStyleSheet(f"color: {ThemeColors.SUCCESS.get()}; font-weight: bold;")
            self.makcuConnectBtn.setText(t("makcu_disconnect", "Disconnect MAKCU"))
        else:
            self.makcuConnectionLabel.setText(t("disconnected", "Disconnected"))
            self.makcuConnectionLabel.setStyleSheet(f"color: {ThemeColors.ERROR.get()}; font-weight: bold;")
            self.makcuConnectBtn.setText(t("makcu_connect", "Connect MAKCU"))

    @staticmethod
    def _makcuModeName(info: dict) -> str:
        """Short name of the connection path for the status label: Direct (physical port), Forwarding (the
        MAKCU Toolkit's virtual COM port) or UDP."""
        if info.get("transport") == "udp":
            return t("makcu_mode_udp", "UDP")
        kind = info.get("kind")
        if kind == "virtual":
            return t("makcu_mode_forwarding", "Forwarding")
        if kind == "physical":
            return t("makcu_mode_direct", "Direct")
        return ""

    def _updateMakcuAimStatus(self):
        """Poll aim status (50 ms timer).

        Also piggybacks a connection-state check on this same tick: this is
        the only recurring timer on this page, and it already calls
        is_makcu_connected() for its own purposes below. Without this,
        _updateMakcuConnectionStatus() (the Connect/Disconnect button text
        + label) only ever refreshes from this page's own four call sites
        (startup load, this page's own toggle, the connect-worker
        callback, a language switch) — a connect/disconnect triggered from
        elsewhere (e.g. the Web Control API) would leave this page's button
        showing the stale state until one of those happened to fire.

        Nothing here is visible while another page is shown, so the tick does nothing then (the first tick after
        the page comes back brings it up to date), and the label is only restyled when its text or colour changes
        (Qt re-polishes a widget on every setStyleSheet(), even for an identical sheet).
        """
        if not self.isVisible():
            return
        try:
            from win_utils.makcu_mouse import is_makcu_connected
            connected = is_makcu_connected()
            # Also when only the connection PATH changed (Direct <-> Forwarding, another port): the label
            # names it, and a reconnect can complete between two ticks without the flag ever reading False.
            link = ""
            if connected:
                from win_utils.makcu_mouse import makcu_connection_info
                link = str(makcu_connection_info().get("summary", ""))
            if connected != self._isMakcuConnected or link != self._makcuLinkShown:
                self._makcuLinkShown = link
                self._updateMakcuConnectionStatus()
            if not connected:
                self._showMakcuAimStatus("—", "font-weight: bold;")
                return
            aiming = bool(getattr(self._config, 'makcu_aim_active', False))
            if aiming:
                self._showMakcuAimStatus(t("aiming", "Aiming"), f"color: {ThemeColors.SUCCESS.get()}; font-weight: bold;")
            else:
                self._showMakcuAimStatus(t("idle", "Idle"), f"color: {ThemeColors.TEXT_SECONDARY.get()}; font-weight: bold;")
        except Exception:
            self._showMakcuAimStatus("—", "font-weight: bold;")

    def _showMakcuAimStatus(self, text: str, css: str) -> None:
        label = self.makcuAimStatusLabel
        if label.text() != text:
            label.setText(text)
        if getattr(self, "_makcuAimCss", None) != css:
            self._makcuAimCss = css
            label.setStyleSheet(css)

    # ──────────────────────────────────────────────
    # Retranslate
    # ──────────────────────────────────────────────

    def retranslateUi(self):
        """刷新翻譯"""
        super().retranslateUi()

        self.viewSegment.setItemText('keys', t("mp_tab_keys", "Keys & HW").replace("&", "&&"))
        self.viewSegment.setItemText('mouse', t("mp_tab_mouse", "Mouse Profile"))
        self.mouseView.retranslate()
        self.keyConflictCard.titleLabel.setText(t("key_conflict_title", "Key Conflict"))

        # 群組標題
        self.aimKeysGroup.titleLabel.setText(t("aim_activation", "Aim Activation"))
        self.fireKeysGroup.titleLabel.setText(t("auto_fire_keys_group", "Auto-Fire Keys"))
        self.makcuConnGroup.titleLabel.setText(t("makcu_connection_group", "MAKCU Connection"))
        self.makcuKeysGroup.titleLabel.setText(t("makcu_keys_group", "MAKCU Keys"))

        # MAKCU Connection cards
        self.makcuComPortCard.titleLabel.setText(t("makcu_com_port", "COM Port"))
        self.makcuComRefreshBtn.setText(t("refresh", "Refresh"))
        self.makcuBaudCard.titleLabel.setText(t("arduino_baud_rate", "Baud Rate"))
        self.makcuConnectionCard.titleLabel.setText(t("connected", "Connected") + " / " + t("disconnected", "Disconnected"))
        self.makcuConnectBtnCard.titleLabel.setText(t("makcu_connect", "Connect MAKCU"))
        self.makcuConnectBtnCard.contentLabel.setText(t("makcu_connect_desc", "Pick a COM port, or leave it on No COM Port to auto-detect (physical or Toolkit virtual port)"))
        self.makcuAimStatusCard.titleLabel.setText(t("aim_status", "Aim Status"))
        self._updateMakcuConnectionStatus()

        # 瞄準按鍵
        self.alwaysAimCard.titleLabel.setText(t("always_aim"))
        self.aimKey1Card.titleLabel.setText(t("aim_key_1"))
        self.aimKey2Card.titleLabel.setText(t("aim_key_2"))
        self.aimKey3Card.titleLabel.setText(t("aim_key_3"))
        self.toggleKeyCard.titleLabel.setText(t("toggle_key"))
        self.toggleKeyCard.contentLabel.setText(t("toggle_aim"))

        # 自動射擊按鍵
        self.fireKey1Card.titleLabel.setText(t("auto_fire_key_1"))
        self.fireKey2Card.titleLabel.setText(t("auto_fire_key_2"))

        # MAKCU Keys
        self.makcuInferenceCard.titleLabel.setText(t("makcu_key_inference", "Detection Button"))
        self.makcuInferenceCard.contentLabel.setText(t("makcu_key_inference_desc", "Hold this mouse button to run detection"))
        self.makcuTriggerCard.titleLabel.setText(t("makcu_aim_trigger_key", "Aim Trigger Button"))
        self.makcuTriggerCard.contentLabel.setText(t("makcu_aim_trigger_key_desc", "Mouse button that activates aiming"))
        self.makcuAimModeCard.titleLabel.setText(t("makcu_aim_mode", "Aim Mode"))
        self.makcuAimModeCard.contentLabel.setText(t("makcu_aim_mode_desc", "Hold: aim while button held  |  Toggle: click to toggle aim on/off"))
        self.makcuDisengageDelayCard.titleLabel.setText(t("makcu_disengage_delay", "Disengage Delay"))
        self.makcuDisengageDelayCard.contentLabel.setText(t("makcu_disengage_delay_desc", "Keep aiming after releasing the aim button (0 = off)"))
        self.makcuAlwaysAimButtonCard.titleLabel.setText(t("makcu_always_aim_button", "Always Aim Button"))
        self.makcuAlwaysAimButtonCard.contentLabel.setText(t("makcu_always_aim_button_desc", "Optional side mouse button that activates Always Aim"))
        self.makcuAlwaysAimModeCard.titleLabel.setText(t("makcu_always_aim_mode", "Always Aim Mode"))
        self.makcuAlwaysAimModeCard.contentLabel.setText(t("makcu_always_aim_mode_desc", "Hold: always-aim while button held  |  Toggle: click to toggle always-aim on/off"))
        self.remoteBtnGroup.titleLabel.setText(t("remote_btn_group", "Remote Mouse Buttons"))
        self.remoteBtnEnableCard.titleLabel.setText(t("remote_btn_enable", "Receive Remote Mouse Buttons"))
        self.remoteBtnEnableCard.contentLabel.setText(t("remote_btn_enable_desc", "Get the GamepadEnhancer PC's mouse buttons over the ViGEm Network connection (same address and token); holding the chosen button engages aim"))
        self.remoteAimButtonCard.titleLabel.setText(t("remote_aim_button", "Remote Aim Button"))
        self.remoteAimButtonCard.contentLabel.setText(t("remote_aim_button_desc", "Remote mouse button that activates aiming"))
        self.makcuTransportCard.titleLabel.setText(t("makcu_transport", "Connection Type"))
        self.makcuTransportCard.contentLabel.setText(t("makcu_transport_desc", "UDP needs a MAKXD on Ethernet/Wi-Fi with plaintext UDP (encrypted UDP is not supported)"))
        self.makcuUdpCard.titleLabel.setText(t("makcu_udp_address", "Device Address"))
        self.makcuUdpCard.contentLabel.setText(t("makcu_udp_address_desc", "IP address and UDP port of the MAKXD"))
        self.makcuDeviceHotkeysCard.titleLabel.setText(t("makcu_device_hotkeys", "Read Hotkeys Through MAKCU"))
        self.makcuDeviceHotkeysCard.contentLabel.setText(t("makcu_device_hotkeys_desc", "Aim, toggle and auto-fire keys also react to the MAKCU's mouse/keyboard (for 2-PC setups; keyboard keys need V4/MAKXD firmware)"))
        self.makcuMoveLockCard.titleLabel.setText(t("makcu_lock_physical_move", "Lock Physical Mouse While Aiming"))
        self.makcuMoveLockCard.contentLabel.setText(t("makcu_lock_physical_move_desc", "Block your own mouse movement while a target is locked; released automatically if aiming stalls"))
        self.makcuSpreadEnableCard.titleLabel.setText(t("makcu_mouse_spread_enable", "Override Firmware Mouse Spread"))
        self.makcuSpreadEnableCard.contentLabel.setText(t("makcu_mouse_spread_enable_desc", "Apply the firmware's own mouse spread live (V4/MAKXD only; not saved to the device)"))
        self.makcuSpreadCard.titleLabel.setText(t("makcu_mouse_spread", "Firmware Mouse Spread"))

        # Rebuild Aim Mode combo options with fresh translations, preserving selection
        current_aim_mode_idx = self.makcuAimModeCombo.currentIndex()
        current_always_aim_mode_idx = self.makcuAlwaysAimModeCombo.currentIndex()
        self._AIM_MODE_OPTIONS = [
            (t("aim_mode_hold", "Hold"), "hold"),
            (t("aim_mode_toggle", "Toggle"), "toggle"),
        ]
        labels = [label for label, _ in self._AIM_MODE_OPTIONS]
        reset_items(self.makcuAimModeCombo, labels, index=current_aim_mode_idx)
        # Always Aim Mode reuses the same option list/translations
        reset_items(self.makcuAlwaysAimModeCombo, labels, index=current_always_aim_mode_idx)

        # 刷新按鍵綁定按鈕文字
        self.aimKey1Btn.refreshText()
        self.aimKey2Btn.refreshText()
        self.aimKey3Btn.refreshText()
        self.toggleKeyBtn.refreshText()
        self.fireKey1Btn.refreshText()
        self.fireKey2Btn.refreshText()

        # Re-run with freshly-translated slot labels/connector text
        self._checkKeyConflicts()
