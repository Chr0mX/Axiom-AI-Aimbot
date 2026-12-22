# status_panel.py
"""
Status Panel in Fluent Design Style (Redesigned)
Uses QLayout and QWidget for layout, providing a modern and clean visual effect.
Supports Windows Acrylic blur effect.
"""
import os
import sys
import time
import ctypes
import logging
import threading
from ctypes import POINTER, pointer, sizeof, byref, WinDLL, c_int
from ctypes.wintypes import DWORD, ULONG
from PyQt6.QtWidgets import (QWidget, QApplication, QVBoxLayout, QHBoxLayout,
                             QLabel, QFrame, QGraphicsDropShadowEffect)
from PyQt6.QtGui import (QPainter, QColor, QPixmap, QBrush, QPainterPath)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal

from core.gpu_monitor import (SENSOR_KEYS, STATUS_NO_GPU, STATUS_NO_NVML, STATUS_OK,
                              GpuMonitor, format_reading, nvml_installed, short_gpu_name)
from core.language_manager import get_text
from version import __version__

# Try to import theme functions from qfluentwidgets
try:
    from qfluentwidgets import isDarkTheme
    HAS_FLUENT_WIDGETS = True
except ImportError:
    HAS_FLUENT_WIDGETS = False
    def isDarkTheme():
        return True  # Default to dark theme

# Import theme color definitions
try:
    from gui.fluent_app.theme_colors import ThemeColors
    HAS_THEME_COLORS = True
except ImportError:
    HAS_THEME_COLORS = False

# --- Optional-module availability, resolved off the GUI thread ---
# update_display() runs on the GUI thread every 50 ms. A first-time `import dxcam` / `import cyndilib` there would
# block the panel for as long as the import takes, so the import is attempted once on a worker thread and the
# panel shows a neutral state until the result is known.
_optional_import_state: dict = {}          # module name -> True / False once the attempt finished
_optional_import_started: set = set()
_optional_import_lock = threading.Lock()


def _optional_module_available(name: str):
    """True / False once ``import name`` has been attempted; None while the first attempt is still running.

    Never imports on the calling thread, except that a module already in ``sys.modules`` counts as available.
    """
    if sys.modules.get(name) is not None:
        return True
    with _optional_import_lock:
        if name in _optional_import_state:
            return _optional_import_state[name]
        if name in _optional_import_started:
            return None
        _optional_import_started.add(name)

    def _probe() -> None:
        try:
            __import__(name)
            ok = True
        except Exception:
            ok = False
        with _optional_import_lock:
            _optional_import_state[name] = ok

    threading.Thread(target=_probe, name=f"status-probe-{name}", daemon=True).start()
    return None


# --- Structures required for Win32 Acrylic effect ---
class _ACCENT_POLICY(ctypes.Structure):
    _fields_ = [
        ("AccentState",   DWORD),
        ("AccentFlags",   DWORD),
        ("GradientColor", DWORD),
        ("AnimationId",   DWORD),
    ]

class _WINCOMPATTRDATA(ctypes.Structure):
    _fields_ = [
        ("Attribute",   DWORD),
        ("Data",        POINTER(_ACCENT_POLICY)),
        ("SizeOfData",  ULONG),
    ]

class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth",    c_int),
        ("cxRightWidth",   c_int),
        ("cyTopHeight",    c_int),
        ("cyBottomHeight", c_int),
    ]

# Constants
_WCA_ACCENT_POLICY = 19
_ACCENT_ENABLE_ACRYLICBLURBEHIND = 4
_ACCENT_DISABLED = 0

# --- Fluent Design color scheme ---
class FluentColors:
    """Fluent Design Color Scheme - Supports Dark/Light themes
    Now integrated with unified color definitions from the ThemeColors module.
    """
    
    @staticmethod
    def to_css_rgba(color: QColor) -> str:
        return f"rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha() / 255.0})"

    @staticmethod
    def get_background_color():
        if HAS_THEME_COLORS:
            return ThemeColors.PANEL_BACKGROUND.qcolor()
        if isDarkTheme():
            return QColor(30, 30, 30, 255)  # Dark theme background
        else:
            return QColor(255, 255, 255, 255)  # Light theme background

    @staticmethod
    def get_text_primary_color():
        if HAS_THEME_COLORS:
            return ThemeColors.TEXT_PRIMARY.qcolor()
        return QColor(255, 255, 255) if isDarkTheme() else QColor(26, 26, 26)
        
    @staticmethod
    def get_text_secondary_color():
        if HAS_THEME_COLORS:
            return ThemeColors.TEXT_SECONDARY.qcolor()
        return QColor(160, 160, 160) if isDarkTheme() else QColor(90, 90, 90)

    @staticmethod
    def get_border_color():
        if HAS_THEME_COLORS:
            return ThemeColors.PANEL_BORDER.qcolor()
        return QColor(255, 255, 255, 20) if isDarkTheme() else QColor(0, 0, 0, 15)

    @staticmethod
    def get_success_color():
        if HAS_THEME_COLORS:
            return ThemeColors.SUCCESS.qcolor()
        return QColor(52, 199, 89) if not isDarkTheme() else QColor(50, 215, 75)
    
    @staticmethod
    def get_error_color():
        if HAS_THEME_COLORS:
            return ThemeColors.ERROR.qcolor()
        return QColor(255, 59, 48) if not isDarkTheme() else QColor(255, 69, 58)
         

class StatusIndicator(QWidget):
    """A simple dot status indicator"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(10, 10) # Slightly smaller
        self._active = False
        self._color = FluentColors.get_error_color()
        
    def set_status(self, active: bool):
        self._active = active
        self._color = FluentColors.get_success_color() if active else FluentColors.get_error_color()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QBrush(self._color))
        painter.setPen(Qt.PenStyle.NoPen)
        # Draw in the middle
        painter.drawEllipse(1, 1, 8, 8)

class StatusRow(QWidget):
    """General status row Widget"""
    def __init__(self, label_text, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Label
        self.label = QLabel(label_text, self)
        self.label.setObjectName("statusLabel")
        
        # Value (can be text or a Widget)
        self.value_label = QLabel("", self)
        self.value_label.setObjectName("statusValue")
        
        # Elastic space
        layout.addWidget(self.label)
        layout.addStretch()
        layout.addWidget(self.value_label)

    def set_value(self, text, color=None):
        self.value_label.setText(text)
        if color:
            self.value_label.setStyleSheet(f"color: {color};")
        else:
            # Reset to default style
            pass

class GpuMonitorThread(QThread):
    """Polls NVML (core/gpu_monitor.py) off the GUI thread.

    Emits readingsReady only when something changed, reads only the sensors
    whose status_panel_gpu_<key> switch is on, and stops polling entirely
    when NVML or a GPU isn't available. Also publishes the runtime-only
    config.gpu_sensor_support for the settings pages' tooltips.
    """

    readingsReady = pyqtSignal(dict)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self._config = config
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        monitor = GpuMonitor()
        status = monitor.start()
        logging.getLogger(__name__).info("[GPU] Monitor status: %s %s", status, monitor.gpu_name)
        last = None
        try:
            while not self._stop.is_set():
                keys = [k for k in SENSOR_KEYS
                        if k not in monitor.unsupported
                        and getattr(self._config, f'status_panel_gpu_{k}', True)]
                readings = monitor.read(keys) if status == STATUS_OK else {}
                support = {'status': status, 'name': monitor.gpu_name,
                           'supported': sorted(monitor.supported) if status == STATUS_OK else []}
                self._config.gpu_sensor_support = support
                payload = dict(support, readings=readings)
                if payload != last:
                    last = payload
                    self.readingsReady.emit(payload)
                if status != STATUS_OK:
                    self._stop.wait()  # nothing to poll until stopped
                    break
                interval = getattr(self._config, 'status_panel_gpu_interval_ms', 1000)
                self._stop.wait(max(250, min(5000, int(interval))) / 1000.0)
        finally:
            monitor.stop()


class StatusPanel(QWidget):
    """
    Status Panel in MacOS style (Widget version)
    Supports Windows Acrylic liquid blur effect.
    """
    # Set to 0 to let it adapt automatically
    PANEL_WIDTH = 0
    PANEL_HEIGHT = 0
    ACRYLIC_PANEL_WIDTH = 0
    ACRYLIC_PANEL_HEIGHT = 0
    BORDER_RADIUS = 24 # MacOS rounded corners

    def __init__(self, config):
        super().__init__()
        self.setObjectName("statusPanelRoot")
        self.config = config
        self._acrylic_enabled = False  # Track if Acrylic is successfully enabled
        self._is_applying_acrylic = False
        self._pending_acrylic_apply = False
        self._shadow_effect = None     # 追蹤陰影特效實例
        
        # --- 視窗基本設定 ---
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )
        # 預設啟用透明背景（acrylic 啟用時會關閉）
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        
        # --- 拖動變數 ---
        self._drag_pos = None
        self._is_dragging = False
        self._auto_nudge_direction = 1

        # --- 這部分是重點：初始化 UI 佈局 ---
        self._init_ui()

        # --- 定時器 ---
        # 50ms to match keys_page.py's aim-status poll (both read the same
        # config.makcu_aim_active field with no push/signal between them —
        # previously this ran at 500ms, ~10x slower than the main window's
        # 50ms poll and ~30x slower than the Web HUD's ~16.7ms broadcast
        # tick, so this panel visibly lagged behind both on every aim-state
        # change instead of just being one more independent poller of the
        # same field.
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_display)
        self.timer.start(50)

        self.auto_nudge_timer = QTimer(self)
        self.auto_nudge_timer.timeout.connect(self._auto_nudge_panel)
        self.auto_nudge_timer.start(5000)

        # --- 緩存狀態 ---
        self.last_theme_dark = isDarkTheme()
        self.last_aim_state = None
        self.last_model_path = None
        self.last_mouse_method = None
        self.last_language = None
        self._last_acrylic_enabled = None  # 追蹤 config 的 acrylic 開關
        self._last_acrylic_alpha = None    # 追蹤 acrylic 不透明度
        self._last_fps_calc_time = 0.0
        self._last_screenshot_frame_count = 0
        self._last_detection_frame_count = 0

        # GPU section (see _update_gpu_section)
        self._gpu_thread = None
        self._gpu_state = {'status': None, 'name': '', 'supported': [], 'readings': {}}
        self._gpu_texts = {}
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_gpu_monitor)

        # 初次設置樣式
        self._apply_panel_size()
        self._update_style()
        self.update_display() # 立即刷新一次內容

    def _update_row_visibility(self):
        """依設定更新狀態面板各元素顯示/隱藏"""
        self.aim_row.setVisible(getattr(self.config, 'status_panel_show_auto_aim', True))
        self.aim_toggle_row.setVisible(getattr(self.config, 'status_panel_show_aim_toggle', True))
        self.preset_config_row.setVisible(getattr(self.config, 'status_panel_show_preset_config', True))
        self.model_row.setVisible(getattr(self.config, 'status_panel_show_model', True))
        self.mouse_row.setVisible(getattr(self.config, 'status_panel_show_mouse_move', True))
        self.mouse_click_row.setVisible(getattr(self.config, 'status_panel_show_mouse_click', True))
        self.screenshot_row.setVisible(getattr(self.config, 'status_panel_show_screenshot_method', True))
        self.screenshot_fps_row.setVisible(getattr(self.config, 'status_panel_show_screenshot_fps', True))
        self.detection_fps_row.setVisible(getattr(self.config, 'status_panel_show_detection_fps', True))
        # Source FPS row is always shown when screenshot method row is shown
        self.source_fps_row.setVisible(getattr(self.config, 'status_panel_show_screenshot_method', True))

    def _apply_panel_size(self):
        """依據當前模式套用面板尺寸"""
        if self._acrylic_enabled:
            self.setFixedSize(self.ACRYLIC_PANEL_WIDTH, self.ACRYLIC_PANEL_HEIGHT)
        else:
            self.setFixedSize(self.PANEL_WIDTH, self.PANEL_HEIGHT)

    def showEvent(self, event):
        """視窗顯示時套用 Acrylic 效果和圓角"""
        super().showEvent(event)
        # 延遲套用，確保 HWND 已完全建立
        QTimer.singleShot(150, self._applyAcrylicEffect)
        QTimer.singleShot(200, self._applyWindowRoundedCorners)

    def resizeEvent(self, event):
        """視窗大小改變時重新套用圓角 region (Win10 fallback)"""
        super().resizeEvent(event)
        self._applyWindowRoundedCorners()

    def _applyWindowRoundedCorners(self):
        """設定視窗圓角
        
        Win11: 使用 DWM DWMWA_WINDOW_CORNER_PREFERENCE
        Win10 fallback: 使用 CreateRoundRectRgn + SetWindowRgn 裁剪視窗
        """
        if sys.platform != 'win32':
            return
        try:
            hwnd = int(self.winId())
            if hwnd == 0:
                return
            dwmapi = WinDLL("dwmapi")
            
            # 嘗試 Win11 DWM 圓角設定
            try:
                DWMWA_WINDOW_CORNER_PREFERENCE = 33
                DWMWCP_DONOTROUND = c_int(1)
                DWMWCP_ROUND = c_int(2)  # 大圓角
                corner_pref = DWMWCP_ROUND if self._acrylic_enabled else DWMWCP_DONOTROUND
                dwmapi.DwmSetWindowAttribute(
                    hwnd, DWORD(DWMWA_WINDOW_CORNER_PREFERENCE),
                    byref(corner_pref), 4
                )
            except Exception:
                pass
            
            # 保險方案：使用 SetWindowRgn 裁剪圓角
            # 某些情況（例如 Tool 視窗）Win11 的 DWM 圓角不一定穩定生效
            gdi32 = WinDLL("gdi32")
            user32 = WinDLL("user32")
            w, h = self.width(), self.height()
            radius = self.BORDER_RADIUS
            rgn = gdi32.CreateRoundRectRgn(0, 0, w + 1, h + 1, radius, radius)
            user32.SetWindowRgn(hwnd, rgn, True)
        except Exception:
            pass

    def _applyAcrylicEffect(self):
        """應用 Windows Acrylic 液態毛玻璃效果到狀態面板
        
        關鍵技術點：
        1. WA_TranslucentBackground 會建立 Layered Window (WS_EX_LAYERED)，
           會繞過 DWM 合成，因此 Acrylic 無法作用。必須關閉。
        2. 必須呼叫 DwmExtendFrameIntoClientArea 將 DWM 玻璃框延伸至整個客戶區，
           這樣 SetWindowCompositionAttribute 的 Acrylic 效果才能在客戶區域渲染。
        3. paintEvent 中使用 CompositionMode_Source 填充透明色，
           讓 DWM 合成的 Acrylic 效果透出。
        """
        if sys.platform != 'win32':
            return

        if self._is_applying_acrylic:
            self._pending_acrylic_apply = True
            return

        self._is_applying_acrylic = True

        enable = getattr(self.config, 'enable_acrylic', True)
        
        try:
            hwnd = int(self.winId())
            if hwnd == 0:
                return

            user32 = WinDLL("user32")
            dwmapi = WinDLL("dwmapi")

            accentPolicy = _ACCENT_POLICY()
            winCompAttrData = _WINCOMPATTRDATA()
            winCompAttrData.Attribute = _WCA_ACCENT_POLICY
            winCompAttrData.SizeOfData = sizeof(accentPolicy)
            winCompAttrData.Data = pointer(accentPolicy)

            if not enable:
                # 停用 Acrylic - 恢復到普通模式
                accentPolicy.AccentState = _ACCENT_DISABLED
                accentPolicy.GradientColor = 0
                accentPolicy.AccentFlags = 0
                accentPolicy.AnimationId = 0
                user32.SetWindowCompositionAttribute(hwnd, pointer(winCompAttrData))
                
                # 恢復 WA_TranslucentBackground 用於圓角透明
                self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                self._acrylic_enabled = False
                
                # 恢復陰影
                self._applyShadowEffect()
                self.main_layout.setContentsMargins(10, 10, 10, 10)
                self._apply_panel_size()
                self._update_style()
                self._applyWindowRoundedCorners()
                self.update()
                return

            # === 啟用 Acrylic ===
            
            # 步驟 1: 關閉 WA_TranslucentBackground
            # Layered window (WS_EX_LAYERED) 繞過 DWM，acrylic 無法生效
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
            
            # 步驟 2: 將 DWM 玻璃框延伸到整個客戶區
            margins = _MARGINS(-1, -1, -1, -1)
            dwmapi.DwmExtendFrameIntoClientArea(hwnd, byref(margins))
            
            # 步驟 3: 嘗試設定 Win11 圓角 (DWMWA_WINDOW_CORNER_PREFERENCE = 33)
            try:
                DWMWA_WINDOW_CORNER_PREFERENCE = 33
                DWMWCP_ROUND = c_int(2)  # 圓角
                dwmapi.DwmSetWindowAttribute(
                    hwnd, DWORD(DWMWA_WINDOW_CORNER_PREFERENCE),
                    byref(DWMWCP_ROUND), sizeof(DWMWCP_ROUND)
                )
            except Exception:
                pass  # Win10 不支援，忽略

            # 步驟 4: 計算 gradientColor
            raw_alpha = getattr(self.config, 'acrylic_window_alpha', 187)
            alpha = max(60, min(255, int(raw_alpha)))
            alpha_hex = hex(alpha)[2:].upper().zfill(2)

            is_dark = isDarkTheme()
            if is_dark:
                gradient_str = f"1A1A1A{alpha_hex}"
            else:
                gradient_str = f"F5F5F5{alpha_hex}"

            # 轉換 RRGGBBAA -> AABBGGRR (Win32 byte order)
            gradient_reversed = ''.join(gradient_str[i:i+2] for i in range(6, -1, -2))
            gradient_color = DWORD(int(gradient_reversed, base=16))

            # 步驟 5: 套用 Acrylic Accent Policy
            accentPolicy.AccentState = _ACCENT_ENABLE_ACRYLICBLURBEHIND
            accentPolicy.GradientColor = gradient_color
            accentPolicy.AccentFlags = DWORD(0x20 | 0x40 | 0x80 | 0x100)  # 啟用陰影邊框
            accentPolicy.AnimationId = DWORD(0)

            user32.SetWindowCompositionAttribute(hwnd, pointer(winCompAttrData))
            self._acrylic_enabled = True
            
            # Acrylic 模式不需要 Qt 層面的陰影和邊距
            self._removeShadowEffect()
            self.main_layout.setContentsMargins(0, 0, 0, 0)
            self._apply_panel_size()
            self._update_style()
            self._applyWindowRoundedCorners()
            self.update()

        except Exception as e:
            print(f"[StatusPanel] 套用 Acrylic 效果失敗: {e}")
            self._acrylic_enabled = False
            # 失敗時恢復 WA_TranslucentBackground
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        finally:
            self._is_applying_acrylic = False
            if self._pending_acrylic_apply:
                self._pending_acrylic_apply = False
                QTimer.singleShot(0, self._applyAcrylicEffect)

    def _applyShadowEffect(self):
        """套用 Qt 陰影特效（非 Acrylic 模式使用）"""
        if self._shadow_effect is None:
            shadow = QGraphicsDropShadowEffect(self)
            shadow.setBlurRadius(20)
            shadow.setColor(QColor(0, 0, 0, 60))
            shadow.setOffset(0, 4)
            self.container.setGraphicsEffect(shadow)
            self._shadow_effect = shadow

    def _removeShadowEffect(self):
        """移除 Qt 陰影特效（Acrylic 模式下 DWM 提供陰影）"""
        self.container.setGraphicsEffect(None)
        self._shadow_effect = None

    def paintEvent(self, event):
        """自訂繪製 - Acrylic 模式下清除背景讓 DWM 毛玻璃透出"""
        if self._acrylic_enabled:
            painter = QPainter(self)
            # CompositionMode_Source: 直接替換像素（不混合）
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)

            # 先清空整個區域，再僅填入圓角客戶區，避免 Acrylic 呈現方角
            painter.fillRect(self.rect(), QColor(0, 0, 0, 0))

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            path = QPainterPath()
            rect = self.rect().adjusted(0, 0, -1, -1)
            path.addRoundedRect(float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()),
                                float(self.BORDER_RADIUS), float(self.BORDER_RADIUS))

            # 使用 alpha=1 而非 alpha=0：
            # alpha=0 可能讓 DWM 將區域視為玻璃框，拖動事件被攔截
            painter.fillPath(path, QColor(0, 0, 0, 1))
            painter.end()
        else:
            # 非 Acrylic 模式：使用預設繪製（WA_TranslucentBackground 處理透明）
            super().paintEvent(event)

    def _init_ui(self):
        """初始化 UI 結構"""
        # 主 Layout
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(10, 10, 10, 10) # Space for shadow

        # 背景容器 (QFrame)，負責圓角和背景色
        self.container = QFrame(self)
        self.container.setObjectName("container")
        
        # Shadow Effect（預設啟用，Acrylic 啟用時會移除）
        self._applyShadowEffect()

        self.container_layout = QVBoxLayout(self.container)
        self.container_layout.setContentsMargins(16, 14, 16, 14)
        self.container_layout.setSpacing(6) # Tighter vertical spacing

        # 1. 標題列
        self.header_layout = QHBoxLayout()
        self.header_layout.setSpacing(12)
        
        # Logo PlaceHolder (用來佔位，保持排版不亂)
        self.logo_placeholder = QLabel()
        self.logo_placeholder.setFixedSize(20, 20)
        self.header_layout.addWidget(self.logo_placeholder)

        # 真正的 Logo (浮動顯示，尺寸較大)
        self.logo_label = QLabel(self.container)
        self.logo_label.setFixedSize(32, 32)
        self.logo_label.setScaledContents(True)
        # 手動定位：讓它重疊在左上角 (根據 layout margins 計算)
        # container margins: 16 (left), 14 (top)
        # placeholder 30x40，logo 40x40
        # 水平：讓 logo 左邊超出 placeholder 一些 → x=6
        # 垂直：與 placeholder 頂部對齊 → y=14，使文字垂直居中於 logo
        self.logo_label.move(10, 10)
        self.logo_label.raise_()

        # Title Group (垂直排列 Title 和 Version，或者水平) -> 採用水平
        self.title_label = QLabel("Axiom")
        self.title_label.setObjectName("titleLabel")
        
        self.version_label = QLabel(f"v{__version__}")
        self.version_label.setObjectName("versionLabel")

        # self.header_layout.addWidget(self.logo_label) # 移除原本的添加
        self.header_layout.addWidget(self.title_label)
        self.header_layout.addWidget(self.version_label)
        self.header_layout.addStretch()

        # 2. 分隔線 (用 QFrame 模擬)
        self.separator = QFrame()
        self.separator.setFrameShape(QFrame.Shape.HLine)
        self.separator.setFrameShadow(QFrame.Shadow.Plain)
        self.separator.setFixedHeight(1)
        self.separator.setObjectName("separator")

        # 3. 狀態行 - 自動瞄準
        self.aim_row = QWidget()
        self.aim_layout = QHBoxLayout(self.aim_row)
        self.aim_layout.setContentsMargins(0, 0, 0, 0)
        self.aim_layout.setSpacing(8)
        
        self.aim_indicator = StatusIndicator()
        self.aim_text_label = QLabel(get_text('aim_status'))
        self.aim_text_label.setObjectName("statusLabel")
        self.aim_status_label = QLabel()
        self.aim_status_label.setObjectName("statusValue")

        self.aim_layout.addWidget(self.aim_indicator)
        self.aim_layout.addWidget(self.aim_text_label)
        self.aim_layout.addStretch()
        self.aim_layout.addWidget(self.aim_status_label)

        # 3.5 狀態行 - Aim Toggle (the persistent toggle state itself, distinct
        # from the Aim Status row above — which reflects whether aim is
        # *actively* engaged this frame, i.e. AimToggle combined with the
        # held-key/MAKCU-button state)
        self.aim_toggle_row = StatusRow(get_text('status_panel_aim_toggle', 'Aim Toggle'))

        # 3.6 狀態行 - Preset/Config — whichever was most recently loaded or
        # saved (ConfigManager.load_config()/save_config()); label switches
        # between "Preset"/"Config" depending on which is active, since
        # they're genuinely different scopes (aim-only vs. every setting).
        # See Config.active_preset_name/active_config_name's docstring.
        self.preset_config_row = StatusRow(get_text('status_panel_preset_config', 'Preset/Config'))

        # 4. 狀態行 - 目前模型
        self.model_row = StatusRow(get_text('status_panel_current_model'))

        # 5. 狀態行 - 滑鼠移動
        self.mouse_row = StatusRow(get_text('mouse_move_method'))

        # 6. 狀態行 - 滑鼠點擊
        self.mouse_click_row = StatusRow(get_text('mouse_click_method'))

        # 7. 狀態行 - 截圖方式
        self.screenshot_row = StatusRow(get_text('screenshot_method'))

        # 8. 狀態行 - 截圖 FPS (measured capture rate)
        self.screenshot_fps_row = StatusRow(get_text('status_panel_screenshot_fps', 'Capture FPS'))

        # 9. 狀態行 - 偵測 FPS
        self.detection_fps_row = StatusRow(get_text('status_panel_detection_fps', 'Inference FPS'))

        # 10. 狀態行 - Source FPS (nominal rate reported by the source device)
        self.source_fps_row = StatusRow(get_text('status_panel_source_fps', 'Source FPS'))

        # 11. GPU section (NVIDIA, via NVML) — hidden unless status_panel_show_gpu
        self.gpu_separator = QFrame()
        self.gpu_separator.setFrameShape(QFrame.Shape.HLine)
        self.gpu_separator.setFrameShadow(QFrame.Shadow.Plain)
        self.gpu_separator.setFixedHeight(1)
        self.gpu_separator.setObjectName("separator")
        self.gpu_header_row = StatusRow(get_text('status_panel_gpu', 'GPU'))
        self.gpu_status_row = StatusRow("")
        self.gpu_rows = {key: StatusRow(self._gpu_label(key)) for key in SENSOR_KEYS}
        for widget in (self.gpu_separator, self.gpu_header_row, self.gpu_status_row, *self.gpu_rows.values()):
            widget.setVisible(False)

        # 加入容器
        self.container_layout.addLayout(self.header_layout)
        self.container_layout.addWidget(self.separator)
        self.container_layout.addSpacing(2) 
        self.container_layout.addWidget(self.aim_row)
        self.container_layout.addWidget(self.aim_toggle_row)
        self.container_layout.addWidget(self.preset_config_row)
        self.container_layout.addWidget(self.model_row)
        self.container_layout.addWidget(self.mouse_row)
        self.container_layout.addWidget(self.mouse_click_row)
        self.container_layout.addWidget(self.screenshot_row)
        self.container_layout.addWidget(self.source_fps_row)
        self.container_layout.addWidget(self.screenshot_fps_row)
        self.container_layout.addWidget(self.detection_fps_row)
        self.container_layout.addWidget(self.gpu_separator)
        self.container_layout.addWidget(self.gpu_header_row)
        self.container_layout.addWidget(self.gpu_status_row)
        for key in SENSOR_KEYS:
            self.container_layout.addWidget(self.gpu_rows[key])
        self.container_layout.addStretch()

        self.main_layout.addWidget(self.container)

        self._load_logo()

    def _load_logo(self):
        """載入 Logo"""
        logo_path = os.path.join(os.path.dirname(__file__), 'logo.png')
        
        if os.path.exists(logo_path):
            self.logo_label.setPixmap(QPixmap(logo_path))
        else:
            self.logo_label.clear()

    def _update_style(self):
        """更新 QSS 樣式表"""
        text_primary = FluentColors.to_css_rgba(FluentColors.get_text_primary_color())
        text_secondary = FluentColors.to_css_rgba(FluentColors.get_text_secondary_color())
        border_color = FluentColors.to_css_rgba(FluentColors.get_border_color())
        
        # 根據 Acrylic 是否啟用決定容器背景
        if self._acrylic_enabled:
            # Acrylic 啟用時：容器背景設為透明，讓 DWM 層的毛玻璃效果透出
            # 不需要圓角（DWM 會處理 Win11 圓角，Win10 為矩形即可）
            container_bg = "transparent"
            container_border = "none"
            container_radius = 0
        else:
            # Acrylic 停用時：使用不透明背景 + 圓角
            bg_color_obj = FluentColors.get_background_color()
            container_bg = FluentColors.to_css_rgba(bg_color_obj)
            container_border = f"1px solid {border_color}"
            container_radius = self.BORDER_RADIUS
        
        style_sheet = f"""
            QWidget#statusPanelRoot {{
                background: transparent;
                border: none;
            }}
            QFrame#container {{
                background-color: {container_bg};
                border: {container_border};
                border-radius: {container_radius}px;
            }}
            QLabel#titleLabel {{
                color: {text_primary};
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                font-size: 18px;
                font-weight: 700;
                background: transparent;
            }}
            QLabel#versionLabel {{
                color: {text_secondary};
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                font-size: 14px;
                padding-top: 3px;
                background: transparent;
            }}
            QLabel#statusLabel {{
                color: {text_primary};
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                font-size: 12px;
                background: transparent;
            }}
            QLabel#statusValue {{
                color: {text_primary};
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                font-size: 12px;
                font-weight: 500;
                background: transparent;
            }}
            QFrame#separator {{
                color: {border_color}; 
                background-color: {border_color}; 
                border: none;
            }}
        """
        self.setStyleSheet(style_sheet)

    def update_display(self):
        """更新顯示數據和主題檢測"""
        
        # 1. 檢查是否顯示
        show_panel = getattr(self.config, 'show_status_panel', True)
        if not show_panel:
            if self.isVisible(): self.hide()
            self._stop_gpu_monitor()
            return
        elif not self.isVisible():
            self.show()

        # 2. 檢查主題變化 (簡單輪詢)
        current_theme_dark = isDarkTheme()
        if current_theme_dark != self.last_theme_dark:
            self.last_theme_dark = current_theme_dark
            self._update_style()
            self._load_logo()
            # 主題變化時重新套用 Acrylic（更新毛玻璃顏色）
            self._applyAcrylicEffect()

        self._update_row_visibility()

        # 2.5 檢查 Acrylic 開關變化（避免透明度拖曳時高頻重入原生 API）
        current_acrylic = getattr(self.config, 'enable_acrylic', True)
        acrylic_changed = (current_acrylic != self._last_acrylic_enabled)
        if acrylic_changed:
            self._last_acrylic_enabled = current_acrylic
            self._applyAcrylicEffect()

        # 3. 獲取數據
        # In MAKCU hold mode read the stream directly so the indicator reflects
        # the physical button state immediately, not system key state.
        _mm_method = getattr(self.config, 'mouse_move_method', '')
        _mm_btn    = getattr(self.config, 'makcu_aim_button', 'lmb')
        _mm_mode   = getattr(self.config, 'makcu_aim_mode', 'hold')
        if _mm_method == 'makcu' and _mm_btn != 'off' and _mm_mode != 'toggle':
            try:
                from win_utils.makcu_mouse import is_makcu_connected, makcu_mouse as _mmd
                if is_makcu_connected():
                    # The same mapping ai_loop uses (lmb/rmb/mmb/side1/side2). This used to test only rmb, so
                    # a middle/side trigger showed "Aiming" while LEFT was held.
                    from core.makcu_buttons import button_held
                    _btn_held = button_held(_mmd, _mm_btn)
                    current_aim = self.config.AimToggle and (
                        bool(getattr(self.config, 'always_aim', False)) or _btn_held
                    )
                else:
                    current_aim = False
            except Exception:
                current_aim = self.config.AimToggle and getattr(self.config, 'makcu_aim_active', False)
        else:
            current_aim = self.config.AimToggle and getattr(self.config, 'makcu_aim_active', False)
        current_model = getattr(self.config, 'model_path', '')
        current_method = getattr(self.config, 'mouse_move_method', 'ddxoft')
        current_screenshot_method = getattr(self.config, 'screenshot_method', 'mss')

        # 檢查是否需要更新 UI 文本 (例如語言改變或狀態改變)
        # 為了簡化，簡單比較關鍵值，或者直接更新所有文字(開銷很小)
        
        # 更新 Aim Status
        if current_aim:
            self.aim_status_label.setText(get_text("status_panel_aiming"))
            self.aim_status_label.setStyleSheet(f"color: {FluentColors.to_css_rgba(FluentColors.get_success_color())};")
            self.aim_indicator.set_status(True)
        else:
            self.aim_status_label.setText(get_text("status_panel_idle"))
            self.aim_status_label.setStyleSheet(f"color: {FluentColors.to_css_rgba(FluentColors.get_error_color())};")
            self.aim_indicator.set_status(False)
        self.aim_text_label.setText(get_text('aim_status'))

        # 更新 Aim Toggle — the raw persistent toggle state (config.AimToggle
        # itself), not the combined current_aim above; flips on the toggle
        # key regardless of whether the aim/MAKCU button is currently held.
        self.aim_toggle_row.label.setText(get_text('status_panel_aim_toggle', 'Aim Toggle'))
        if getattr(self.config, 'AimToggle', False):
            self.aim_toggle_row.set_value(
                get_text("status_panel_on"), FluentColors.to_css_rgba(FluentColors.get_success_color()))
        else:
            self.aim_toggle_row.set_value(
                get_text("status_panel_off"), FluentColors.to_css_rgba(FluentColors.get_error_color()))

        # 更新 Preset/Config — whichever was most recently loaded/saved
        # (ConfigManager.load_config()/save_config()); preset takes display
        # priority since it's the narrower, more frequently-swapped scope,
        # falling back to the full config's name when no preset is active.
        _preset_name = getattr(self.config, 'active_preset_name', '') or ''
        _config_name = getattr(self.config, 'active_config_name', '') or ''
        if _preset_name:
            _pc_label, _pc_value = get_text('status_panel_preset', 'Preset'), _preset_name
        elif _config_name:
            _pc_label, _pc_value = get_text('status_panel_config', 'Config'), _config_name
        else:
            _pc_label, _pc_value = get_text('status_panel_preset_config', 'Preset/Config'), "None"
        if len(_pc_value) > 25: _pc_value = _pc_value[:22] + "..."
        self.preset_config_row.label.setText(_pc_label)
        self.preset_config_row.set_value(_pc_value)

        # 更新 Model
        model_name = os.path.basename(current_model) if current_model else "None"
        if len(model_name) > 25: model_name = model_name[:22] + "..."
        self.model_row.label.setText(get_text('status_panel_current_model'))
        self.model_row.set_value(model_name)

        # 更新 Mouse Method
        mouse_map = {'sendinput': 'SendInput', 'mouse_event': 'mouse_event', 'ddxoft': 'ddxoft', 'arduino': 'Arduino', 'makcu': 'MAKCU', 'xbox': 'Xbox 360'}
        disp_method = mouse_map.get(current_method, str(current_method))
        
        # 連線狀態檢查
        method_color = None
        if current_method == 'ddxoft':
            try:
                from win_utils import ddxoft_mouse
                if ddxoft_mouse.is_available():
                    disp_method += " ✓"
                    method_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
                else:
                    disp_method += " ✗"
                    method_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
            except ImportError:
                 pass
        elif current_method == 'arduino':
            try:
                from win_utils import is_arduino_connected
                if is_arduino_connected():
                    disp_method += " ✓"
                    method_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
                else:
                    disp_method += " ✗"
                    method_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
            except ImportError:
                disp_method += " ✗"
                method_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
        elif current_method == 'makcu':
            try:
                from win_utils import is_makcu_connected
                if is_makcu_connected():
                    disp_method += " ✓"
                    method_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
                else:
                    disp_method += " ✗"
                    method_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
            except ImportError:
                disp_method += " ✗"
                method_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
        elif current_method == 'xbox':
            try:
                from win_utils import is_xbox_connected
                if is_xbox_connected():
                    disp_method += " ✓"
                    method_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
                else:
                    disp_method += " ✗"
                    method_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
            except ImportError:
                disp_method += " ✗"
                method_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
        
        self.mouse_row.label.setText(get_text('mouse_move_method'))
        self.mouse_row.set_value(disp_method, method_color)

        # 更新 Mouse Click Method
        current_click = getattr(self.config, 'mouse_click_method', 'mouse_event')
        click_map = {'sendinput': 'SendInput', 'mouse_event': 'mouse_event', 'ddxoft': 'ddxoft', 'arduino': 'Arduino', 'makcu': 'MAKCU', 'xbox': 'Xbox 360'}
        disp_click = click_map.get(current_click, str(current_click))
        click_color = None
        if current_click == 'ddxoft':
            try:
                from win_utils import ddxoft_mouse
                if ddxoft_mouse.is_available():
                    disp_click += " ✓"
                    click_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
                else:
                    disp_click += " ✗"
                    click_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
            except ImportError:
                pass
        elif current_click == 'arduino':
            try:
                from win_utils import is_arduino_connected
                if is_arduino_connected():
                    disp_click += " ✓"
                    click_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
                else:
                    disp_click += " ✗"
                    click_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
            except ImportError:
                disp_click += " ✗"
                click_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
        elif current_click == 'makcu':
            try:
                from win_utils import is_makcu_connected
                if is_makcu_connected():
                    disp_click += " ✓"
                    click_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
                else:
                    disp_click += " ✗"
                    click_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
            except ImportError:
                disp_click += " ✗"
                click_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
        elif current_click == 'xbox':
            try:
                from win_utils import is_xbox_connected
                if is_xbox_connected():
                    disp_click += " ✓"
                    click_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
                else:
                    disp_click += " ✗"
                    click_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
            except ImportError:
                disp_click += " ✗"
                click_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
        self.mouse_click_row.label.setText(get_text('mouse_click_method'))
        self.mouse_click_row.set_value(disp_click, click_color)

        # 更新 Screenshot Method
        screenshot_map = {'mss': 'MSS', 'dxcam': 'DXcam', 'uvc': 'UVC', 'ndi': 'NDI', 'udp': 'UDP'}
        disp_screenshot = screenshot_map.get(current_screenshot_method, str(current_screenshot_method))
        screenshot_color = None

        if current_screenshot_method == 'dxcam':
            _dx_ok = _optional_module_available('dxcam')
            if _dx_ok is None:                   # first import still running on a worker thread
                disp_screenshot += " …"
            elif _dx_ok:
                disp_screenshot += " ✓"
                screenshot_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
            else:
                disp_screenshot += " ✗"
                screenshot_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
        elif current_screenshot_method == 'mss':
            disp_screenshot += " ✓"
            screenshot_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
        elif current_screenshot_method == 'uvc':
            disp_screenshot += " ✓"
            screenshot_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
        elif current_screenshot_method == 'ndi':
            _ndi_ok = _optional_module_available('cyndilib')
            if _ndi_ok is None:                  # first import still running on a worker thread
                disp_screenshot += " …"
            elif _ndi_ok:
                disp_screenshot += " ✓"
                screenshot_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
            else:
                disp_screenshot += " ✗"
                screenshot_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
        elif current_screenshot_method == 'udp':
            disp_screenshot += " ✓"
            screenshot_color = FluentColors.to_css_rgba(FluentColors.get_success_color())

        self.screenshot_row.label.setText(get_text('screenshot_method'))
        self.screenshot_row.set_value(disp_screenshot, screenshot_color)

        # 更新 Source FPS (nominal rate from device/monitor) ──────────────────
        source_method = str(getattr(self.config, 'screenshot_method', 'mss')).lower()
        if source_method == 'udp':
            # udp_recv_fps = assembled frames/sec straight from the sender;
            # source_nominal_fps for UDP is only the local decode throughput.
            nominal_fps = float(getattr(self.config, 'udp_recv_fps', 0.0))
        else:
            nominal_fps = float(getattr(self.config, 'source_nominal_fps', 0.0))

        _source_label_map = {
            'uvc':   get_text('status_panel_source_fps_uvc',    'UVC Source FPS'),
            'ndi':   get_text('status_panel_source_fps_ndi',    'NDI Source FPS'),
            'udp':   get_text('status_panel_source_fps_udp',    'UDP Stream FPS'),
            'dxcam': get_text('status_panel_source_fps_screen', 'Monitor Refresh'),
            'mss':   get_text('status_panel_source_fps_screen', 'Monitor Refresh'),
        }
        source_fps_label = _source_label_map.get(source_method,
                           get_text('status_panel_source_fps', 'Source FPS'))
        self.source_fps_row.label.setText(source_fps_label)
        if nominal_fps > 0:
            unit = "fps" if source_method == 'udp' else "Hz"
            fps_text = f"{nominal_fps:.0f} {unit}"
            fps_color = None
            if source_method == 'udp':
                # Surface real packet loss directly in the status panel instead of
                # only in the log — makes the verdict visible at a glance without
                # digging through logs or running a separate benchmark.
                dropped_fps = float(getattr(self.config, 'udp_dropped_fps', 0.0))
                if dropped_fps >= 1.0:
                    fps_text += f"  ⚠ {dropped_fps:.0f} dropped/s"
                    fps_color = FluentColors.to_css_rgba(FluentColors.get_error_color())
                else:
                    fps_color = FluentColors.to_css_rgba(FluentColors.get_success_color())
            self.source_fps_row.set_value(fps_text, fps_color)
        else:
            self.source_fps_row.set_value("—")

        # 更新 Screenshot/Detection FPS ────────────────────────────────────────
        now = time.perf_counter()
        screenshot_count = int(getattr(self.config, 'screenshot_frame_count', 0))
        detection_count = int(getattr(self.config, 'detection_frame_count', 0))
        if self._last_fps_calc_time <= 0.0:
            self._last_fps_calc_time = now
            self._last_screenshot_frame_count = screenshot_count
            self._last_detection_frame_count = detection_count

        elapsed = now - self._last_fps_calc_time
        if elapsed >= 0.5:
            screenshot_fps = max(0.0, (screenshot_count - self._last_screenshot_frame_count) / elapsed)
            detection_fps = max(0.0, (detection_count - self._last_detection_frame_count) / elapsed)

            self._last_fps_calc_time = now
            self._last_screenshot_frame_count = screenshot_count
            self._last_detection_frame_count = detection_count

            self.screenshot_fps_row.set_value(f"{screenshot_fps:.1f}")
            self.detection_fps_row.set_value(f"{detection_fps:.1f}")

        self.screenshot_fps_row.label.setText(get_text('status_panel_screenshot_fps', 'Screenshot FPS'))
        self.detection_fps_row.label.setText(get_text('status_panel_detection_fps', 'Detection FPS'))

        self._update_gpu_section()

    # ── GPU section ─────────────────────────────────────────────────────────
    _GPU_LABELS = {
        'temp': 'Temp', 'hotspot': 'Hotspot', 'util': 'Usage', 'vram': 'VRAM',
        'fan': 'Fan', 'core_clock': 'Core Clock', 'mem_clock': 'Mem Clock',
        'power': 'Power', 'voltage': 'Voltage',
    }

    @classmethod
    def _gpu_label(cls, key):
        return get_text(f'status_panel_gpu_{key}', cls._GPU_LABELS[key])

    @staticmethod
    def _set_text_if_changed(label, text):
        if label.text() != text:
            label.setText(text)

    def _start_gpu_monitor(self):
        if self._gpu_thread is not None:
            return
        # Check up front so a missing package shows at once, not only after
        # the thread's first report.
        status = None if nvml_installed() else STATUS_NO_NVML
        self._gpu_state = {'status': status, 'name': '', 'supported': [], 'readings': {}}
        self._gpu_texts = {}
        self._gpu_thread = GpuMonitorThread(self.config, self)
        self._gpu_thread.readingsReady.connect(self._on_gpu_readings)
        self._gpu_thread.start()

    def _stop_gpu_monitor(self):
        thread = self._gpu_thread
        if thread is None:
            return
        self._gpu_thread = None
        thread.readingsReady.disconnect(self._on_gpu_readings)
        thread.stop()
        thread.wait(2000)

    def _on_gpu_readings(self, payload):
        self._gpu_state = payload
        for key, value in payload.get('readings', {}).items():
            text = format_reading(key, value)
            if self._gpu_texts.get(key) != text:
                self._gpu_texts[key] = text
                self.gpu_rows[key].set_value(text)
        name = payload.get('name') or ''
        self._set_text_if_changed(self.gpu_header_row.value_label, short_gpu_name(name))
        if self.gpu_header_row.value_label.toolTip() != name:
            self.gpu_header_row.value_label.setToolTip(name)

    def _update_gpu_section(self):
        """Start/stop polling and show the rows the switches and GPU allow."""
        try:
            self._update_gpu_section_inner()
        except Exception:
            if not getattr(self, '_gpu_error_logged', False):
                self._gpu_error_logged = True
                logging.getLogger(__name__).exception("[GPU] Status panel GPU section failed")

    def _update_gpu_section_inner(self):
        enabled = bool(getattr(self.config, 'status_panel_show_gpu', False))
        if enabled:
            self._start_gpu_monitor()
        else:
            self._stop_gpu_monitor()

        status = self._gpu_state.get('status')
        supported = set(self._gpu_state.get('supported') or ())
        self.gpu_separator.setVisible(enabled)
        self.gpu_header_row.setVisible(enabled)
        self._set_text_if_changed(self.gpu_header_row.label, get_text('status_panel_gpu', 'GPU'))
        problem = {
            None: get_text('status_panel_gpu_checking', 'Checking…'),
            STATUS_NO_NVML: get_text('status_panel_gpu_no_nvml', 'NVML not installed'),
            STATUS_NO_GPU: get_text('status_panel_gpu_no_gpu', 'No NVIDIA GPU'),
        }.get(status)
        self.gpu_status_row.setVisible(enabled and problem is not None)
        if problem is not None:
            self._set_text_if_changed(self.gpu_status_row.value_label, problem)
        for key, row in self.gpu_rows.items():
            row.setVisible(enabled and status == STATUS_OK and key in supported
                           and bool(getattr(self.config, f'status_panel_gpu_{key}', True)))
            self._set_text_if_changed(row.label, self._gpu_label(key))

    def closeEvent(self, event):
        self._stop_gpu_monitor()
        super().closeEvent(event)

    def _auto_nudge_panel(self):
        """每 5 秒水平位移 1px，方向在右/左之間交替"""
        if not self.isVisible() or self._is_dragging:
            return

        self.move(self.x() + self._auto_nudge_direction, self.y())
        self._auto_nudge_direction *= -1

    # --- 拖動邏輯 ---
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self._is_dragging = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event):
        if self._is_dragging and self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._is_dragging = False
            self._drag_pos = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
