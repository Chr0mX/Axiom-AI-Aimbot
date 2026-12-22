# theme_colors.py
"""
Theme Colors Definition Module
Defines colors for all GUI elements in light and dark themes.
Supports loading custom colors from theme_colors.json.
"""

import json
import logging
import os
from PyQt6.QtGui import QColor
from dataclasses import dataclass
from typing import Tuple, Dict, Any

from core import ui_accent as _ui_accent
from core import ui_style as _ui_style

logger = logging.getLogger(__name__)

try:
    from qfluentwidgets import isDarkTheme
    HAS_FLUENT_WIDGETS = True
except ImportError:
    HAS_FLUENT_WIDGETS = False
    def isDarkTheme():
        return False


# ============================================================
# JSON Color Config Loader
# ============================================================

class ColorConfigLoader:
    """Loads color configuration from a JSON file"""
    
    _instance = None
    _config: Dict[str, Any] = {}
    _loaded = False
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def __init__(self):
        if not ColorConfigLoader._loaded:
            self._load_config()
    
    def _load_config(self):
        """Loads the JSON configuration file"""
        try:
            # Try multiple possible paths
            from core.paths import user_path
            possible_paths = [
                user_path("theme_colors.json"),
                os.path.join(os.path.dirname(__file__), "..", "..", "..", "theme_colors.json"),
                os.path.join(os.path.dirname(__file__), "..", "..", "theme_colors.json"),
                "theme_colors.json",
            ]
            
            for path in possible_paths:
                abs_path = os.path.abspath(path)
                if os.path.exists(abs_path):
                    with open(abs_path, 'r', encoding='utf-8') as f:
                        ColorConfigLoader._config = json.load(f)
                        ColorConfigLoader._loaded = True
                        logger.info("[ThemeColors] Custom color config loaded: %s", abs_path)
                        return
                        
        except Exception as e:
            logger.warning("[ThemeColors] Failed to load color config, using defaults: %s", e)
        
        ColorConfigLoader._config = {}
        ColorConfigLoader._loaded = True
    
    def get_color(self, *keys, default_light: str = "#000000", default_dark: str = "#FFFFFF") -> Tuple[str, str]:
        """
        Gets color from configuration
        
        Args:
            *keys: Path keys in config, e.g., ("primary_colors", "primary")
            default_light: Default light color value
            default_dark: Default dark color value
        
        Returns:
            (light_color, dark_color) tuple
        """
        try:
            value = ColorConfigLoader._config
            for key in keys:
                value = value[key]
            
            if isinstance(value, dict):
                return (value.get("light", default_light), value.get("dark", default_dark))
            return (default_light, default_dark)
        except (KeyError, TypeError):
            return (default_light, default_dark)
    
    def get_rgba_color(self, *keys, 
                       default_light: Tuple[int, int, int, int] = (0, 0, 0, 255),
                       default_dark: Tuple[int, int, int, int] = (255, 255, 255, 255)) -> Tuple[Tuple, Tuple]:
        """
        Gets RGBA color from configuration
        
        Args:
            *keys: Path keys in config
            default_light: Default light RGBA value
            default_dark: Default dark RGBA value
        
        Returns:
            (light_rgba, dark_rgba) tuple
        """
        try:
            value = ColorConfigLoader._config
            for key in keys:
                value = value[key]
            
            if isinstance(value, dict):
                light = value.get("light", list(default_light))
                dark = value.get("dark", list(default_dark))
                return (tuple(light), tuple(dark))
            return (default_light, default_dark)
        except (KeyError, TypeError):
            return (default_light, default_dark)


# Global config loader instance
_config_loader = ColorConfigLoader.get_instance()


@dataclass
class ColorPair:
    """Color pair for light and dark themes"""
    light: str  # Color hex code for light theme
    dark: str   # Color hex code for dark theme
    
    def get(self) -> str:
        """Returns the corresponding color based on the current theme"""
        return self.dark if isDarkTheme() else self.light
    
    def qcolor(self) -> QColor:
        """Returns QColor object"""
        return QColor(self.get())
    
    @classmethod
    def from_config(cls, *keys, default_light: str = "#000000", default_dark: str = "#FFFFFF") -> 'ColorPair':
        """Creates ColorPair from configuration file"""
        light, dark = _config_loader.get_color(*keys, default_light=default_light, default_dark=default_dark)
        return cls(light=light, dark=dark)


@dataclass  
class ColorPairWithAlpha:
    """Color pair with alpha for light and dark themes"""
    light: Tuple[int, int, int, int]  # (R, G, B, A)
    dark: Tuple[int, int, int, int]   # (R, G, B, A)
    
    def get(self) -> Tuple[int, int, int, int]:
        """Returns the corresponding color based on the current theme"""
        return self.dark if isDarkTheme() else self.light
    
    def qcolor(self) -> QColor:
        """Returns QColor object"""
        r, g, b, a = self.get()
        return QColor(r, g, b, a)
    
    @classmethod
    def from_config(cls, *keys,
                    default_light: Tuple[int, int, int, int] = (0, 0, 0, 255),
                    default_dark: Tuple[int, int, int, int] = (255, 255, 255, 255)) -> 'ColorPairWithAlpha':
        """Creates ColorPairWithAlpha from configuration file"""
        light, dark = _config_loader.get_rgba_color(*keys, default_light=default_light, default_dark=default_dark)
        return cls(light=light, dark=dark)


@dataclass
class AccentColorPair(ColorPair):
    """The brand/accent colour: the user's chosen accent (``core.ui_accent``) wins over the defaults,
    so changing it recolours every widget that reads ``ThemeColors.ACCENT``/``PRIMARY`` at paint time."""

    def get(self) -> str:
        if not _ui_style.is_glass():              # classic look: the app's fixed blue (theme_colors.json may override)
            return super().get()
        return _ui_accent.get_accent()


class ThemeColors:
    """
    Theme Colors Definition Class
    Colors for all GUI elements are defined here.
    Supports loading custom colors from theme_colors.json.
    """
    
    # ============================================================
    # Main Brand / Accent Color
    # ============================================================
    PRIMARY = AccentColorPair.from_config(
        "primary_colors", "primary",
        default_light="#0078D4",
        default_dark="#7ea2ff"
    )

    ACCENT = AccentColorPair.from_config(
        "primary_colors", "accent",
        default_light="#0078D4",
        default_dark="#7ea2ff"
    )
    
    # ============================================================
    # Background Colors
    # ============================================================
    BACKGROUND_PRIMARY = ColorPair.from_config(
        "background_colors", "primary",
        default_light="#FFFFFF",
        default_dark="#202020"
    )

    BACKGROUND_SECONDARY = ColorPair.from_config(
        "background_colors", "secondary",
        default_light="#F3F3F3",
        default_dark="#2B2B2B"
    )

    BACKGROUND_TERTIARY = ColorPair.from_config(
        "background_colors", "tertiary",
        default_light="#E5E5E5",
        default_dark="#383838"
    )

    BACKGROUND_CARD = ColorPair.from_config(
        "background_colors", "card",
        default_light="#FFFFFF",
        default_dark="#2D2D2D"
    )

    BACKGROUND_HOVER = ColorPair.from_config(
        "background_colors", "hover",
        default_light="#E9E9E9",
        default_dark="#3D3D3D"
    )

    BACKGROUND_PRESSED = ColorPair.from_config(
        "background_colors", "pressed",
        default_light="#DBDBDB",
        default_dark="#4A4A4A"
    )
    
    # ============================================================
    # 文字色
    # ============================================================
    TEXT_PRIMARY = ColorPair.from_config(
        "text_colors", "primary",
        default_light="#1A1A1A",
        default_dark="#FFFFFF"
    )

    TEXT_SECONDARY = ColorPair.from_config(
        "text_colors", "secondary",
        default_light="#606060",
        default_dark="#ABABAB"
    )

    TEXT_TERTIARY = ColorPair.from_config(
        "text_colors", "tertiary",
        default_light="#8A8A8A",
        default_dark="#787878"
    )

    TEXT_DISABLED = ColorPair.from_config(
        "text_colors", "disabled",
        default_light="#A0A0A0",
        default_dark="#5D5D5D"
    )

    TEXT_LINK = ColorPair.from_config(
        "text_colors", "link",
        default_light="#0067C0",
        default_dark="#7ea2ff"
    )
    
    # ============================================================
    # 邊框色
    # ============================================================
    BORDER_DEFAULT = ColorPair.from_config(
        "border_colors", "default",
        default_light="#D6D6D6",
        default_dark="#454545"
    )

    BORDER_STRONG = ColorPair.from_config(
        "border_colors", "strong",
        default_light="#ABABAB",
        default_dark="#6B6B6B"
    )

    BORDER_SUBTLE = ColorPair.from_config(
        "border_colors", "subtle",
        default_light="#EBEBEB",
        default_dark="#3A3A3A"
    )
    
    # ============================================================
    # 狀態色
    # ============================================================
    SUCCESS = ColorPair.from_config(
        "status_colors", "success",
        default_light="#34C759",
        default_dark="#32D74B"
    )
    
    WARNING = ColorPair.from_config(
        "status_colors", "warning",
        default_light="#FF9500",
        default_dark="#FFD60A"
    )
    
    ERROR = ColorPair.from_config(
        "status_colors", "error",
        default_light="#FF3B30",
        default_dark="#FF453A"
    )
    
    INFO = ColorPair.from_config(
        "status_colors", "info",
        default_light="#007AFF",
        default_dark="#0A84FF"
    )
    
    # ============================================================
    # Overlay (覆蓋層) 顏色
    # ============================================================
    OVERLAY_FOV = ColorPairWithAlpha.from_config(
        "overlay_colors", "fov",
        default_light=(255, 0, 0, 180),
        default_dark=(255, 60, 60, 200)
    )
    
    OVERLAY_BOX = ColorPairWithAlpha.from_config(
        "overlay_colors", "detection_box",
        default_light=(0, 200, 0, 200),
        default_dark=(50, 255, 50, 220)
    )
    
    OVERLAY_CONFIDENCE_TEXT = ColorPairWithAlpha.from_config(
        "overlay_colors", "confidence_text",
        default_light=(255, 200, 0, 220),
        default_dark=(255, 255, 0, 240)
    )
    
    OVERLAY_DETECT_RANGE = ColorPairWithAlpha.from_config(
        "overlay_colors", "detect_range",
        default_light=(0, 100, 200, 80),
        default_dark=(0, 140, 255, 90)
    )

    # Lock-retention boundary and locked-box highlight (green = aiming,
    # amber = lock held while the target is briefly missing, cyan = target
    # tracked outside the control FOV: kept, not aimed at).
    OVERLAY_RETENTION_FOV = ColorPairWithAlpha.from_config(
        "overlay_colors", "retention_fov",
        default_light=(80, 80, 80, 150),
        default_dark=(255, 255, 255, 90)
    )

    OVERLAY_LOCK_AIMING = ColorPairWithAlpha.from_config(
        "overlay_colors", "lock_aiming",
        default_light=(0, 170, 90, 240),
        default_dark=(0, 255, 140, 240)
    )

    OVERLAY_LOCK_DECAYING = ColorPairWithAlpha.from_config(
        "overlay_colors", "lock_decaying",
        default_light=(220, 130, 0, 240),
        default_dark=(255, 170, 0, 240)
    )

    OVERLAY_LOCK_TRACK_ONLY = ColorPairWithAlpha.from_config(
        "overlay_colors", "lock_track_only",
        default_light=(0, 140, 200, 240),
        default_dark=(0, 200, 255, 240)
    )

    OVERLAY_TRACER = ColorPairWithAlpha.from_config(
        "overlay_colors", "tracer",
        default_light=(255, 255, 255, 200),
        default_dark=(255, 255, 255, 200)
    )

    OVERLAY_AIM_MARKER = ColorPairWithAlpha.from_config(
        "overlay_colors", "aim_marker",
        default_light=(255, 80, 80, 220),
        default_dark=(255, 80, 80, 220)
    )

    # Second, distinctly-colored marker at the locked target's post-
    # prediction/Kalman point (see overlay.py's show_aim_prediction_marker) —
    # cyan rather than OVERLAY_AIM_MARKER's red so the two are unambiguous
    # even drawn on top of each other.
    OVERLAY_PREDICTED_AIM_MARKER = ColorPairWithAlpha.from_config(
        "overlay_colors", "predicted_aim_marker",
        default_light=(80, 210, 255, 230),
        default_dark=(80, 210, 255, 230)
    )

    # Anchor Prediction debug overlay (show_anchor_debug): the predicted box, its
    # centre cross, the direction arrow and the readout. Violet so it can't be
    # mistaken for the actual box, the red aim X or the cyan predicted-aim ring.
    OVERLAY_ANCHOR_PREDICTED = ColorPairWithAlpha.from_config(
        "overlay_colors", "anchor_predicted",
        default_light=(170, 90, 235, 235),
        default_dark=(190, 120, 255, 235)
    )

    # Anchor FOV (core/anchor_fov.py): the anchor point, its link to the FOV
    # centre and the predicted anchor are teal; a lost anchor turns the FOV
    # and its label amber so "following" vs "lost/holding" reads at a glance.
    OVERLAY_ANCHOR_FOV = ColorPairWithAlpha.from_config(
        "overlay_colors", "anchor_fov",
        default_light=(0, 150, 150, 235),
        default_dark=(0, 220, 200, 235)
    )
    OVERLAY_ANCHOR_FOV_LOST = ColorPairWithAlpha.from_config(
        "overlay_colors", "anchor_fov_lost",
        default_light=(220, 120, 0, 235),
        default_dark=(255, 170, 40, 235)
    )

    # Target link (core/target_relations.py): the connecting line between the two competing detections.
    # Near = the one closer to the crosshair, far = the other; the same pair of colours is used for the
    # line gradient and the end markers on every overlay surface.
    OVERLAY_LINK_NEAR = ColorPairWithAlpha.from_config(
        "overlay_colors", "link_near",
        default_light=(0, 160, 80, 235),
        default_dark=(60, 235, 130, 235)
    )
    OVERLAY_LINK_FAR = ColorPairWithAlpha.from_config(
        "overlay_colors", "link_far",
        default_light=(200, 40, 140, 235),
        default_dark=(255, 100, 200, 235)
    )

    # vigem_network stick gauge (overlay.py's _draw_stick_gauge)
    OVERLAY_STICK_RING = ColorPairWithAlpha.from_config(
        "overlay_colors", "stick_ring",
        default_light=(255, 255, 255, 140),
        default_dark=(255, 255, 255, 140)
    )
    OVERLAY_STICK_DEADZONE = ColorPairWithAlpha.from_config(
        "overlay_colors", "stick_deadzone",
        default_light=(255, 200, 0, 170),
        default_dark=(255, 200, 0, 170)
    )
    OVERLAY_STICK_DOT = ColorPairWithAlpha.from_config(
        "overlay_colors", "stick_dot",
        default_light=(0, 230, 140, 240),
        default_dark=(0, 230, 140, 240)
    )

    # ============================================================
    # 狀態面板 (Status Panel) 顏色
    # ============================================================
    PANEL_BACKGROUND = ColorPairWithAlpha.from_config(
        "status_panel_colors", "background",
        default_light=(255, 255, 255, 255),
        default_dark=(30, 30, 30, 255)
    )
    
    PANEL_BORDER = ColorPairWithAlpha.from_config(
        "status_panel_colors", "border",
        default_light=(0, 0, 0, 15),
        default_dark=(255, 255, 255, 20)
    )
    
    PANEL_SHADOW = ColorPairWithAlpha.from_config(
        "status_panel_colors", "shadow",
        default_light=(0, 0, 0, 40),
        default_dark=(0, 0, 0, 60)
    )
    
    PANEL_TITLE = ColorPair.from_config(
        "status_panel_colors", "title",
        default_light="#1A1A1A",
        default_dark="#FFFFFF"
    )
    
    PANEL_VERSION = ColorPair.from_config(
        "status_panel_colors", "version",
        default_light="#8A8A8A",
        default_dark="#707070"
    )
    
    PANEL_SEPARATOR = ColorPairWithAlpha.from_config(
        "status_panel_colors", "separator",
        default_light=(0, 0, 0, 10),
        default_dark=(255, 255, 255, 15)
    )
    
    # ============================================================
    # 導航列 (Navigation) 顏色
    # ============================================================
    NAV_BACKGROUND = ColorPair.from_config(
        "navigation_colors", "background",
        default_light="#F3F3F3",
        default_dark="#202020"
    )
    
    NAV_ITEM_HOVER = ColorPair.from_config(
        "navigation_colors", "item_hover",
        default_light="#E5E5E5",
        default_dark="#353535"
    )
    
    NAV_ITEM_SELECTED = ColorPair.from_config(
        "navigation_colors", "item_selected",
        default_light="#DCDCDC",
        default_dark="#404040"
    )
    
    NAV_ITEM_TEXT = ColorPair.from_config(
        "navigation_colors", "item_text",
        default_light="#3A3A3A",
        default_dark="#E0E0E0"
    )
    
    NAV_ITEM_ICON = ColorPair.from_config(
        "navigation_colors", "item_icon",
        default_light="#3A3A3A",
        default_dark="#E0E0E0"
    )
    
    # ============================================================
    # 設定卡片 (Setting Card) 顏色
    # ============================================================
    CARD_BACKGROUND = ColorPair.from_config(
        "card_colors", "background",
        default_light="#FFFFFF",
        default_dark="#2D2D2D"
    )
    
    CARD_BORDER = ColorPair.from_config(
        "card_colors", "border",
        default_light="#EBEBEB",
        default_dark="#3A3A3A"
    )
    
    CARD_TITLE = ColorPair.from_config(
        "card_colors", "title",
        default_light="#1A1A1A",
        default_dark="#FFFFFF"
    )
    
    CARD_DESCRIPTION = ColorPair.from_config(
        "card_colors", "description",
        default_light="#606060",
        default_dark="#ABABAB"
    )
    
    CARD_ICON = ColorPair.from_config(
        "card_colors", "icon",
        default_light="#3A3A3A",
        default_dark="#CCCCCC"
    )
    
    # ============================================================
    # 按鈕 (Button) 顏色
    # ============================================================
    BUTTON_PRIMARY_BG = ColorPair.from_config(
        "button_colors", "primary", "background",
        default_light="#0078D4",
        default_dark="#7ea2ff"
    )

    BUTTON_PRIMARY_TEXT = ColorPair.from_config(
        "button_colors", "primary", "text",
        default_light="#FFFFFF",
        default_dark="#000000"
    )

    BUTTON_PRIMARY_HOVER = ColorPair.from_config(
        "button_colors", "primary", "hover",
        default_light="#106EBE",
        default_dark="#3DB8FF"
    )

    BUTTON_PRIMARY_PRESSED = ColorPair.from_config(
        "button_colors", "primary", "pressed",
        default_light="#005A9E",
        default_dark="#2AABF0"
    )

    BUTTON_SECONDARY_BG = ColorPair.from_config(
        "button_colors", "secondary", "background",
        default_light="#F0F0F0",
        default_dark="#404040"
    )

    BUTTON_SECONDARY_TEXT = ColorPair.from_config(
        "button_colors", "secondary", "text",
        default_light="#1A1A1A",
        default_dark="#FFFFFF"
    )

    BUTTON_SECONDARY_HOVER = ColorPair.from_config(
        "button_colors", "secondary", "hover",
        default_light="#E5E5E5",
        default_dark="#505050"
    )

    BUTTON_SECONDARY_PRESSED = ColorPair.from_config(
        "button_colors", "secondary", "pressed",
        default_light="#D0D0D0",
        default_dark="#606060"
    )

    BUTTON_DISABLED_BG = ColorPair.from_config(
        "button_colors", "disabled", "background",
        default_light="#F5F5F5",
        default_dark="#2D2D2D"
    )

    BUTTON_DISABLED_TEXT = ColorPair.from_config(
        "button_colors", "disabled", "text",
        default_light="#A0A0A0",
        default_dark="#5D5D5D"
    )
    
    # ============================================================
    # 開關 (Switch) 顏色
    # ============================================================
    SWITCH_OFF_BG = ColorPair.from_config(
        "switch_colors", "off", "background",
        default_light="#CCCCCC",
        default_dark="#4A4A4A"
    )
    
    SWITCH_OFF_THUMB = ColorPair.from_config(
        "switch_colors", "off", "thumb",
        default_light="#FFFFFF",
        default_dark="#9A9A9A"
    )
    
    SWITCH_ON_BG = ColorPair.from_config(
        "switch_colors", "on", "background",
        default_light="#0078D4",
        default_dark="#7ea2ff"
    )
    
    SWITCH_ON_THUMB = ColorPair.from_config(
        "switch_colors", "on", "thumb",
        default_light="#FFFFFF",
        default_dark="#000000"
    )
    
    # ============================================================
    # 滑桿 (Slider) 顏色
    # ============================================================
    SLIDER_TRACK = ColorPair.from_config(
        "slider_colors", "track",
        default_light="#E0E0E0",
        default_dark="#4A4A4A"
    )
    
    SLIDER_FILL = ColorPair.from_config(
        "slider_colors", "fill",
        default_light="#0078D4",
        default_dark="#7ea2ff"
    )
    
    SLIDER_THUMB = ColorPair.from_config(
        "slider_colors", "thumb",
        default_light="#FFFFFF",
        default_dark="#FFFFFF"
    )
    
    SLIDER_THUMB_BORDER = ColorPair.from_config(
        "slider_colors", "thumb_border",
        default_light="#0078D4",
        default_dark="#7ea2ff"
    )
    
    # ============================================================
    # 下拉框 (ComboBox) 顏色
    # ============================================================
    COMBOBOX_BG = ColorPair.from_config(
        "combobox_colors", "background",
        default_light="#FFFFFF",
        default_dark="#2D2D2D"
    )
    
    COMBOBOX_BORDER = ColorPair.from_config(
        "combobox_colors", "border",
        default_light="#D6D6D6",
        default_dark="#454545"
    )
    
    COMBOBOX_TEXT = ColorPair.from_config(
        "combobox_colors", "text",
        default_light="#1A1A1A",
        default_dark="#FFFFFF"
    )
    
    COMBOBOX_DROPDOWN_BG = ColorPair.from_config(
        "combobox_colors", "dropdown_background",
        default_light="#FFFFFF",
        default_dark="#2D2D2D"
    )
    
    COMBOBOX_ITEM_HOVER = ColorPair.from_config(
        "combobox_colors", "item_hover",
        default_light="#E9E9E9",
        default_dark="#3D3D3D"
    )
    
    # ============================================================
    # 輸入框 (Input) 顏色
    # ============================================================
    INPUT_BG = ColorPair.from_config(
        "input_colors", "background",
        default_light="#FFFFFF",
        default_dark="#2D2D2D"
    )
    
    INPUT_BORDER = ColorPair.from_config(
        "input_colors", "border",
        default_light="#D6D6D6",
        default_dark="#454545"
    )
    
    INPUT_BORDER_FOCUS = ColorPair.from_config(
        "input_colors", "border_focus",
        default_light="#0078D4",
        default_dark="#7ea2ff"
    )
    
    INPUT_TEXT = ColorPair.from_config(
        "input_colors", "text",
        default_light="#1A1A1A",
        default_dark="#FFFFFF"
    )
    
    INPUT_PLACEHOLDER = ColorPair.from_config(
        "input_colors", "placeholder",
        default_light="#8A8A8A",
        default_dark="#787878"
    )
    
    # ============================================================
    # 對話框 (Dialog) 顏色
    # ============================================================
    DIALOG_BACKGROUND = ColorPair.from_config(
        "dialog_colors", "background",
        default_light="#FFFFFF",
        default_dark="rgba(45, 45, 45, 0.95)"
    )
    
    DIALOG_OVERLAY = ColorPairWithAlpha.from_config(
        "dialog_colors", "overlay",
        default_light=(0, 0, 0, 80),
        default_dark=(0, 0, 0, 120)
    )
    
    DIALOG_TITLE = ColorPair.from_config(
        "dialog_colors", "title",
        default_light="#1A1A1A",
        default_dark="#FFFFFF"
    )
    
    DIALOG_CONTENT = ColorPair.from_config(
        "dialog_colors", "content",
        default_light="#3A3A3A",
        default_dark="#CCCCCC"
    )
    
    # 對話框項目 (Dialog Item) 顏色 - 用於語言選擇卡片等
    DIALOG_ITEM_BACKGROUND = ColorPair.from_config(
        "dialog_colors", "item_background",
        default_light="rgba(0, 0, 0, 0.03)",
        default_dark="rgba(255, 255, 255, 0.05)"
    )
    
    DIALOG_ITEM_BORDER = ColorPair.from_config(
        "dialog_colors", "item_border",
        default_light="rgba(0, 0, 0, 0.08)",
        default_dark="rgba(255, 255, 255, 0.1)"
    )
    
    DIALOG_ITEM_HOVER = ColorPair.from_config(
        "dialog_colors", "item_hover",
        default_light="rgba(0, 0, 0, 0.06)",
        default_dark="rgba(255, 255, 255, 0.1)"
    )
    
    # ============================================================
    # 提示 (Tooltip) 顏色
    # ============================================================
    TOOLTIP_BG = ColorPair.from_config(
        "tooltip_colors", "background",
        default_light="#2D2D2D",
        default_dark="#F0F0F0"
    )
    
    TOOLTIP_TEXT = ColorPair.from_config(
        "tooltip_colors", "text",
        default_light="#FFFFFF",
        default_dark="#1A1A1A"
    )
    
    # ============================================================
    # 滾動條 (Scrollbar) 顏色
    # ============================================================
    SCROLLBAR_BG = ColorPair.from_config(
        "scrollbar_colors", "background",
        default_light="#F5F5F5",
        default_dark="#2D2D2D"
    )
    
    SCROLLBAR_THUMB = ColorPair.from_config(
        "scrollbar_colors", "thumb",
        default_light="#C0C0C0",
        default_dark="#5A5A5A"
    )
    
    SCROLLBAR_THUMB_HOVER = ColorPair.from_config(
        "scrollbar_colors", "thumb_hover",
        default_light="#A0A0A0",
        default_dark="#707070"
    )
    
    # ============================================================
    # 標籤/徽章 (Tag/Badge) 顏色
    # ============================================================
    TAG_DEFAULT_BG = ColorPair.from_config(
        "tag_colors", "default", "background",
        default_light="#E8E8E8",
        default_dark="#3D3D3D"
    )
    
    TAG_DEFAULT_TEXT = ColorPair.from_config(
        "tag_colors", "default", "text",
        default_light="#3A3A3A",
        default_dark="#E0E0E0"
    )
    
    TAG_PRIMARY_BG = ColorPair.from_config(
        "tag_colors", "primary", "background",
        default_light="#E6F2FF",
        default_dark="#0A3A5A"
    )
    
    TAG_PRIMARY_TEXT = ColorPair.from_config(
        "tag_colors", "primary", "text",
        default_light="#0067C0",
        default_dark="#7ea2ff"
    )
    
    TAG_SUCCESS_BG = ColorPair.from_config(
        "tag_colors", "success", "background",
        default_light="#E6F9ED",
        default_dark="#0A3A1A"
    )
    
    TAG_SUCCESS_TEXT = ColorPair.from_config(
        "tag_colors", "success", "text",
        default_light="#1A8F3C",
        default_dark="#32D74B"
    )
    
    TAG_WARNING_BG = ColorPair.from_config(
        "tag_colors", "warning", "background",
        default_light="#FFF4E6",
        default_dark="#3A2A0A"
    )
    
    TAG_WARNING_TEXT = ColorPair.from_config(
        "tag_colors", "warning", "text",
        default_light="#B86E00",
        default_dark="#FFD60A"
    )
    
    TAG_ERROR_BG = ColorPair.from_config(
        "tag_colors", "error", "background",
        default_light="#FFE6E6",
        default_dark="#3A0A0A"
    )
    
    TAG_ERROR_TEXT = ColorPair.from_config(
        "tag_colors", "error", "text",
        default_light="#CC2929",
        default_dark="#FF453A"
    )


    # ============================================================
    # Glass surfaces (floating navigation, cards, value pills, backdrop)
    # Alpha colours so they sit on acrylic, a plain fill or the painted backdrop alike.
    # ============================================================
    GLASS_CARD = ColorPairWithAlpha.from_config(
        "glass", "card", default_light=(255, 255, 255, 150), default_dark=(255, 255, 255, 11))
    GLASS_CARD_BORDER = ColorPairWithAlpha.from_config(
        "glass", "card_border", default_light=(90, 90, 150, 46), default_dark=(255, 255, 255, 34))
    GLASS_ROW_HOVER = ColorPairWithAlpha.from_config(
        "glass", "row_hover", default_light=(90, 90, 160, 16), default_dark=(255, 255, 255, 13))
    GLASS_DIVIDER = ColorPairWithAlpha.from_config(
        "glass", "divider", default_light=(60, 60, 110, 26), default_dark=(255, 255, 255, 16))
    GLASS_PILL = ColorPairWithAlpha.from_config(
        "glass", "pill", default_light=(255, 255, 255, 210), default_dark=(255, 255, 255, 18))
    GLASS_PILL_BORDER = ColorPairWithAlpha.from_config(
        "glass", "pill_border", default_light=(90, 90, 150, 70), default_dark=(255, 255, 255, 62))
    GLASS_TRACK = ColorPairWithAlpha.from_config(
        "glass", "track", default_light=(70, 70, 120, 46), default_dark=(255, 255, 255, 34))
    GLASS_TEXT = ColorPairWithAlpha.from_config(
        "glass", "text", default_light=(28, 30, 52, 255), default_dark=(244, 245, 252, 255))
    GLASS_TEXT_MUTED = ColorPairWithAlpha.from_config(
        "glass", "text_muted", default_light=(104, 108, 138, 255), default_dark=(152, 158, 184, 255))
    GLASS_BACKDROP_TOP = ColorPairWithAlpha.from_config(
        "glass", "backdrop_top", default_light=(246, 244, 253, 255), default_dark=(24, 26, 52, 255))
    GLASS_BACKDROP_BOTTOM = ColorPairWithAlpha.from_config(
        "glass", "backdrop_bottom", default_light=(228, 231, 247, 255), default_dark=(10, 11, 24, 255))


# ============================================================
# 輔助函數
# ============================================================

def to_css_rgba(color: QColor) -> str:
    """將 QColor 轉換為 CSS rgba() 字串"""
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha() / 255.0:.2f})"


# 導出常用顏色類和函數
__all__ = [
    'ThemeColors',
    'ColorPair',
    'ColorPairWithAlpha',
    'to_css_rgba',
]
