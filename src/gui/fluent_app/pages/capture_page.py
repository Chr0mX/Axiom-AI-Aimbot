# capture_page.py
"""Capture Page — Screenshot Method, UVC, NDI, UDP, Preview settings"""

import logging
import os
import socket
import sys
import subprocess
import time
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QMessageBox, QVBoxLayout
from qfluentwidgets import (
    FluentIcon,
    ComboBox, PushButton, BodyLabel, SegmentedWidget,
    CaptionLabel, LineEdit,
)
from ..components.ui_kit import Card, SettingCard, SwitchSettingCard, SettingCardGroup
from ..components.slider_spin_card import SliderSpinCard
from .capture_data_view import DataCollectionView
from ..components.notify import notify
from ..components.workers import run_in_worker, track as track_worker
from ..base_page import BasePage
from ..language_manager import t
from core.hud_categories import CATEGORY_ORDER, CATEGORY_LABELS, parse_hud_status
from core.paths import src_dir
from core.uvc_engine import ENGINES, apply_engine, engine_from_config, saved_engine, video_format_choices

logger = logging.getLogger(__name__)

# DirectShow engine choice (core/uvc_engine.py): labels in ENGINES order.
_UVC_ENGINE_LABELS = ("OpenCV (default)", "Native DLL (v2)", "FFmpeg subprocess")
_PREVIEW_DESC = ("Shows the live capture stream (UVC / NDI / UDP) in the side panel. "
                 "Weapon detection works with this off.")

_UVC_ENGINE_DESC = (
    "OpenCV: the standard DirectShow wrapper. Native DLL: directshow_capture.dll owns the "
    "capture graph for lower, OBS-like latency (MJPEG and NV12 only; the DLL must be present). "
    "FFmpeg: an external ffmpeg.exe, which fails loudly instead of silently substituting a "
    "format when OpenCV misreports the negotiated state."
)

# Apex's own real item-rarity colors — a fixed game-domain palette, not a UI
# theme element (analogous to crosshair_color_r/g/b or the Web ESP overlay's
# BOX_THEMES: literal RGB the user never toggles between light/dark, so this
# deliberately does NOT go through ThemeColors).
_RARITY_SWATCH_COLORS: dict[str, str] = {
    "common": "#d1d1d1",
    "rare": "#4185f4",
    "epic": "#b641f4",
    "legendary": "#e8a339",
}


class _WeaponStatusPanel(Card):
    """Read-only per-category HUD status readout (weapon / fire mode /
    attachments), populated from hud_inference.get_hud_results() via
    hud_categories.parse_hud_status(). Only meaningful for second_inference_mode
    == 'v2_onnx' (the YOLO icon detector) — v1_ocr/off keep using the plain
    ocrResultCard/ocrResultLabel instead, since OCR's raw text lines don't map
    to these categories at all.

    Each field is a disabled ComboBox (greyed, non-interactive — the simplest
    way to get read-only "dropdown" chrome without a hand-rolled style) with a
    small rarity-colored swatch beside it for the attachment-type fields;
    Weapon and Fire Mode carry no rarity, so they show no swatch."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fields: dict[str, tuple[QFrame, ComboBox]] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(10)
        outer.addWidget(CaptionLabel("Weapon Status"))

        weapon_row = QHBoxLayout()
        weapon_row.setSpacing(8)
        weapon_row.addWidget(BodyLabel("Weapon"))
        self._weaponCombo = ComboBox()
        self._weaponCombo.setEnabled(False)
        self._weaponCombo.addItem("—")
        weapon_row.addWidget(self._weaponCombo, 1)
        outer.addLayout(weapon_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        attachment_categories = [c for c in CATEGORY_ORDER if c != "weapon"]
        cols = 4
        for i, category in enumerate(attachment_categories):
            row, col = divmod(i, cols)
            cell = QVBoxLayout()
            cell.setSpacing(2)
            cell.addWidget(CaptionLabel(CATEGORY_LABELS[category]))
            field_row = QHBoxLayout()
            field_row.setSpacing(6)
            swatch = QFrame()
            swatch.setFixedSize(14, 14)
            swatch.setStyleSheet("background: transparent; border-radius: 3px;")
            field_row.addWidget(swatch)
            combo = ComboBox()
            combo.setEnabled(False)
            combo.addItem("None")
            combo.setMinimumWidth(110)
            field_row.addWidget(combo, 1)
            cell.addLayout(field_row)
            grid.addLayout(cell, row, col)
            self._fields[category] = (swatch, combo)
        outer.addLayout(grid)

    def setStatus(self, status: dict) -> None:
        """status: hud_categories.parse_hud_status()'s return value."""
        weapon = status.get("weapon")
        self._setCombo(self._weaponCombo, weapon["value"] if weapon else "—")
        for category, (swatch, combo) in self._fields.items():
            entry = status.get(category)
            self._setCombo(combo, entry["value"] if entry else "None")
            rarity = entry["rarity"] if entry else None
            color = _RARITY_SWATCH_COLORS.get(rarity)
            swatch.setStyleSheet(
                f"background: {color}; border: 1px solid rgba(0,0,0,0.3); border-radius: 3px;"
                if color else "background: transparent; border-radius: 3px;"
            )

    @staticmethod
    def _setCombo(combo: ComboBox, text: str) -> None:
        # Rebuilding on every tick (this refreshes every 500ms) would steal
        # focus/flicker for no reason when nothing actually changed.
        if combo.count() == 1 and combo.itemText(0) == text:
            return
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(text)
        combo.blockSignals(False)


def _run_installer_script(python_exe: str, script_path: str, timeout_s: float = 900.0):
    """Run an installer script and return ``(ok, text, command)``: ``text`` is stdout on success, the error otherwise."""
    command = f"{python_exe} {script_path}"
    try:
        result = subprocess.run([python_exe, script_path], check=True, text=True, capture_output=True,
                                timeout=timeout_s)
        return True, (result.stdout or "").strip(), command
    except subprocess.CalledProcessError as exc:
        parts = [p.strip() for p in (getattr(exc, "stderr", None), getattr(exc, "stdout", None)) if p]
        return False, "\n".join(parts) if parts else str(exc), command
    except subprocess.TimeoutExpired:
        return False, f"The installer did not finish within {int(timeout_s // 60)} minutes and was stopped.", command


_local_ips_cache: "list[str] | None" = None


def _get_local_ips() -> list[str]:
    """Return non-loopback IPv4 addresses for this machine.

    getaddrinfo(gethostname()) can wait seconds on a machine with a broken resolver, so this is only called from a
    worker thread (see CapturePage._refreshLocalIps); the GUI reads the cached result.
    """
    global _local_ips_cache
    ips = _lookup_local_ips()
    _local_ips_cache = list(ips)
    return ips


def _lookup_local_ips() -> list[str]:
    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            if info[0] == socket.AF_INET:
                ip = info[4][0]
                if ip and not ip.startswith('127.'):
                    if ip not in ips:
                        ips.append(ip)
    except Exception:
        pass
    if not ips:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            if ip and not ip.startswith('127.'):
                ips.append(ip)
        except Exception:
            pass
    return ips


class _UvcProbeWorker(QThread):
    """Enumerates supported UVC resolutions/FPS off the Qt main thread.

    list_supported_uvc_resolutions()/list_supported_uvc_fps() (screen_capture.py)
    open a cv2.VideoCapture and cycle many set()/get() calls — each a real
    driver round-trip. Running that synchronously on the GUI thread (the old
    behavior) freezes the UI for the duration. A combined worker (not two
    separate ones) also avoids two near-simultaneous competing opens against
    the same device index.
    """

    resultReady = pyqtSignal(int, list, list, list)  # (generation, resolutions, fps_list, device_names)

    def __init__(self, generation, device, method, width, height, parent=None):
        super().__init__(parent)
        self._generation = generation
        self._device = device
        self._method = method
        self._width = width
        self._height = height

    def run(self):
        from core.screen_capture import (
            list_supported_uvc_resolutions, list_supported_uvc_fps, list_uvc_device_names,
        )
        # Belt-and-suspenders: screen_capture.py's probe helpers already
        # guard their own cv2 calls, but an unhandled exception escaping a
        # QThread.run() can still take the whole app down (observed on some
        # driver stacks where cv2.VideoCapture.isOpened() reports True on a
        # handle that's actually broken). Never let this thread die loudly.
        try:
            resolutions = list_supported_uvc_resolutions(self._device, self._method)
        except Exception:
            resolutions = []
        try:
            # FPS is probed at the caller's configured resolution (matching
            # the original _refreshUvcFps behavior), not whatever the
            # resolution enumeration happened to find first.
            fps_list = list_supported_uvc_fps(self._device, self._width, self._height, self._method)
        except Exception:
            fps_list = []
        try:
            device_names = list_uvc_device_names()
        except Exception:
            device_names = []
        self.resultReady.emit(self._generation, resolutions, fps_list, device_names)


class CapturePage(BasePage):
    """Capture Settings Page — Screenshot Method, UVC, NDI, Preview"""

    def __init__(self, parent=None):
        super().__init__("tab_capture", parent)
        self._config = None
        self._isLoadingConfig = False
        self._scan_started: float = 0.0
        self._uvc_probe_generation = 0
        self._uvc_probe_worker = None
        self._ndiInstalling = False
        self._localIps: list = list(_local_ips_cache or [])
        self._last_device_refresh = 0.0  # monotonic time of the last _refreshDevices()
        self._devices_method = ''  # screenshot_method the device lists were built for
        self._view = 'capture'                # 'capture' | 'data' (segmented tab at the top of the page)
        self._wanted: dict = {}               # capture group -> visibility its own rules want (before the tab gate)
        self._initWidgets()
        self.dataView = DataCollectionView(self.scrollWidget, self)
        self._initLayout()
        self._connectSignals()
        self._markAdvancedCards()
        self.addAdvancedSwitch()
        self._refreshLocalIps()

    def _refreshLocalIps(self) -> None:
        """Look up this PC's addresses off the GUI thread (a slow resolver used to stall start-up and every
        language switch) and fill in the UDP cards when they arrive."""
        run_in_worker(_get_local_ips, on_done=self._onLocalIpsReady, name="local-ips")

    def _onLocalIpsReady(self, ips) -> None:
        self._localIps = list(ips or [])
        self.udpSystemIpCard.contentLabel.setText(f"Stream to: {', '.join(self._localIps) if self._localIps else '—'}")
        combo = self.udpBindIpCombo
        wanted = str(getattr(self._config, 'udp_bind_ip', '0.0.0.0')) if self._config else combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(["0.0.0.0"] + self._localIps)
        idx = combo.findText(wanted)
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def setConfig(self, config):
        """Full load: widgets plus device work (UVC probe, NDI discovery)."""
        self._config = config
        self._loadFromConfig(devices=True)
        self._last_device_refresh = time.monotonic()
        self._devices_method = str(getattr(config, 'screenshot_method', '')).lower()

    def refreshFromConfig(self):
        """Light re-sync for the 1 s window tick: widgets only. No NDI
        discovery (it can block ~3 s and used to force a reconnect), no UVC
        probe, and the device/resolution combos aren't cleared."""
        if not self._config:
            return
        method = str(getattr(self._config, 'screenshot_method', '')).lower()
        self._loadFromConfig(devices=False)
        # The method was changed elsewhere (e.g. Web Control): enumerate the
        # new source's devices once, as switching it here would.
        if method != self._devices_method:
            self._refreshDevices()

    # ──────────────────────────────────────────────
    # Capture | Data Collection tab
    # ──────────────────────────────────────────────

    def _captureGroups(self):
        return (self.captureGroup, self.uvcGroup, self.ndiGroup, self.udpGroup, self.previewGroup,
                self.ocrGroup, self.weaponStatusWidget)

    def _setGroupVisible(self, widget, visible: bool):
        """Capture groups keep their own visibility rules; the tab only gates them (the wanted state is remembered)."""
        self._wanted[widget] = bool(visible)
        widget.setVisible(bool(visible) and self._view == 'capture')

    def _applyView(self):
        capture = self._view == 'capture'
        for w in self._captureGroups():
            w.setVisible(self._wanted.get(w, True) and capture)
        self.dataView.group.setVisible(not capture)
        self.dataView.statusGroup.setVisible(not capture)

    def _onViewChanged(self, key):
        self._view = 'data' if key == 'data' else 'capture'
        self._applyView()

    def _refreshDevices(self):
        """UVC probe / NDI discovery for the active method."""
        if not self._config:
            return
        self._last_device_refresh = time.monotonic()
        method = str(getattr(self._config, 'screenshot_method', '')).lower()
        self._devices_method = method
        if method == 'uvc':
            self._startUvcProbeDelayed()
        elif method == 'ndi':
            self._refreshNdiSources()

    def showEvent(self, event):
        super().showEvent(event)
        # Re-enumerate devices on page open, at most every 10 s.
        if self._config and time.monotonic() - self._last_device_refresh >= 10.0:
            self._refreshDevices()
        if self._config and str(getattr(self._config, 'screenshot_method', '')).lower() == 'uvc':
            # Cheap config read after the uvc_actual_* fix below — no device
            # I/O, so no throttle needed. Resolution/FPS support lists don't
            # change for a stable device+driver, so unlike the hw-info
            # readout, those aren't worth re-enumerating just from switching
            # back to this tab; _loadFromConfig() and the explicit change
            # handlers already cover the cases where they'd actually differ.
            self._queryUvcHwInfo()

    # ──────────────────────────────────────────────
    # Widget initialisation
    # ──────────────────────────────────────────────

    def _initWidgets(self):
        # === Capture Method ===
        self.captureGroup = SettingCardGroup(t("capture_method_group", "Capture"), self.scrollWidget)

        self.screenshotMethodCombo = ComboBox()
        self.screenshotMethodCombo.addItems(["mss", "dxcam", "uvc", "ndi", "udp"])
        self.screenshotMethodCombo.setMinimumWidth(150)
        self.screenshotMethodCard = SettingCard(
            FluentIcon.CAMERA,
            t("screenshot_method"),
            "",
            self.captureGroup
        )
        self.screenshotMethodCard.hBoxLayout.addWidget(self.screenshotMethodCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.screenshotMethodCard.hBoxLayout.addSpacing(16)

        # Shown as FPS; stored as config.screenshot_interval (seconds per
        # capture), so a rate like 144 isn't limited to whole milliseconds.
        self.screenshotIntervalCard = SliderSpinCard(
            FluentIcon.CAMERA,
            t("capture_fps_limit", "Capture FPS Limit"),
            10, 1000,
            suffix="FPS",
            description=t("capture_fps_limit_desc",
                          "Maximum captures per second. For UDP/UVC, set this to your stream's FPS."),
            parent=self.captureGroup
        )


        # === UVC Camera ===
        # Field order mirrors OBS's V4L2/DirectShow source properties panel:
        # capture method, device, resolution, FPS, video format, then a
        # read-only "active values" readout with its own refresh controls.
        self.uvcGroup = SettingCardGroup("UVC Camera", self.scrollWidget)

        self.uvcCaptureMethodCombo = ComboBox()
        self.uvcCaptureMethodCombo.addItems(["msmf", "dshow", "any"])
        self.uvcCaptureMethodCombo.setMinimumWidth(140)
        self.uvcCaptureMethodCard = SettingCard(
            FluentIcon.CAMERA,
            "UVC Capture Method",
            "msmf recommended for 1080p60 on Windows 10/11. If negotiation "
            "fails despite the device working fine in other DirectShow apps "
            "(e.g. OBS), try 'dshow' — it unlocks the DirectShow Engine "
            "option below. 'any' lets OpenCV auto-pick a backend.",
            self.uvcGroup
        )
        self.uvcCaptureMethodCard.hBoxLayout.addWidget(self.uvcCaptureMethodCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcCaptureMethodCard.hBoxLayout.addSpacing(16)

        # DirectShow engine — only meaningful when uvcCaptureMethodCombo == 'dshow'.
        # One choice instead of two switches whose illegal combination (V2 + FFmpeg)
        # had to be patched afterwards: OpenCV's wrapper (V1, default), the native
        # directshow_capture.dll (V2, owns the graph directly for lower, OBS-like
        # latency) or an ffmpeg.exe subprocess. Persisted as uvc_dshow_backend +
        # uvc_ffmpeg_enabled (core/uvc_engine.py maps them).
        self.uvcEngineCombo = ComboBox()
        self.uvcEngineCombo.addItems(list(_UVC_ENGINE_LABELS))
        self.uvcEngineCombo.setMinimumWidth(240)
        self.uvcEngineCard = SettingCard(
            FluentIcon.SPEED_HIGH,
            "DirectShow Engine",
            _UVC_ENGINE_DESC,
            self.uvcGroup
        )
        self.uvcEngineCard.hBoxLayout.addWidget(self.uvcEngineCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcEngineCard.hBoxLayout.addSpacing(16)

        self.uvcDeviceCombo = ComboBox()
        self.uvcDeviceCombo.setMinimumWidth(260)
        self.uvcDeviceCard = SettingCard(
            FluentIcon.CAMERA,
            "Device",
            "Select the UVC capture device",
            self.uvcGroup
        )
        self.uvcDeviceCard.hBoxLayout.addWidget(self.uvcDeviceCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcDeviceCard.hBoxLayout.addSpacing(16)

        self.uvcResolutionCombo = ComboBox()
        self.uvcResolutionCombo.setMinimumWidth(180)
        self.uvcResolutionCard = SettingCard(
            FluentIcon.FULL_SCREEN,
            "Resolution",
            "Auto-detect supported resolutions",
            self.uvcGroup
        )
        self.uvcResolutionCard.hBoxLayout.addWidget(self.uvcResolutionCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcResolutionCard.hBoxLayout.addSpacing(16)

        self.uvcFpsCombo = ComboBox()
        self.uvcFpsCombo.addItems(["30", "60", "120", "144", "165", "240"])
        self.uvcFpsCombo.setCurrentText("60")
        self.uvcFpsCombo.setMinimumWidth(120)
        self.uvcFpsCard = SettingCard(
            FluentIcon.SPEED_MEDIUM,
            "FPS",
            "",
            self.uvcGroup
        )
        self.uvcFpsCard.hBoxLayout.addWidget(self.uvcFpsCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcFpsCard.hBoxLayout.addSpacing(16)

        self.uvcVideoFormatCombo = ComboBox()
        self.uvcVideoFormatCombo.addItems(["MJPEG", "YUY2", "NV12", "YUV420P"])
        self.uvcVideoFormatCombo.setMinimumWidth(120)
        self.uvcVideoFormatCard = SettingCard(
            FluentIcon.VIDEO,
            "Video Format",
            "MJPEG (compressed) recommended for 1080p60+; YUY2/NV12/YUV420P "
            "are raw and need much more USB bandwidth at the same "
            "resolution/FPS.",
            self.uvcGroup
        )
        self.uvcVideoFormatCard.hBoxLayout.addWidget(self.uvcVideoFormatCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcVideoFormatCard.hBoxLayout.addSpacing(16)

        # Applies to every UVC capture method (not just ffmpeg) — see
        # uvc_crop_mode's docstring in config.py for the dshow/msmf-specific
        # caveat (freezes the crop rect only; no throughput/CPU benefit there
        # since that capture path is already in-process with no pipe).
        self.uvcCropModeCombo = ComboBox()
        self.uvcCropModeCombo.addItems(["Dynamic", "Fixed (centered)"])
        self.uvcCropModeCombo.setMinimumWidth(160)
        self.uvcCropModeCard = SettingCard(
            FluentIcon.ZOOM_IN,
            "Crop Mode",
            "Dynamic: Axiom crops per-frame to the live Detection Range. "
            "Fixed: the crop rectangle is frozen (centered) at capture-start "
            "instead — a Detection Range change then needs a capture restart "
            "to take effect. With the FFmpeg toggle on, the crop also "
            "happens inside ffmpeg itself before the frame is piped back, "
            "so far less data crosses the subprocess pipe; otherwise this "
            "only freezes which region is used, no throughput difference.",
            self.uvcGroup
        )
        self.uvcCropModeCard.hBoxLayout.addWidget(self.uvcCropModeCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcCropModeCard.hBoxLayout.addSpacing(16)

        # === FFmpeg mode options (only relevant/visible when dshow + V1 + FFmpeg toggle is on) ===
        self.uvcFfmpegPathEdit = LineEdit()
        self.uvcFfmpegPathEdit.setPlaceholderText("auto-detect (bundled ffmpeg/ or system PATH)")
        self.uvcFfmpegPathEdit.setMinimumWidth(260)
        self.uvcFfmpegPathCard = SettingCard(
            FluentIcon.FOLDER,
            "FFmpeg Path",
            "Optional override — path to ffmpeg.exe. Leave blank to "
            "auto-detect (ffmpeg/ffmpeg.exe next to Axiom, then system PATH). "
            "Get an LGPL build from ffmpeg.org's build list if needed.",
            self.uvcGroup
        )
        self.uvcFfmpegPathCard.hBoxLayout.addWidget(self.uvcFfmpegPathEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcFfmpegPathCard.hBoxLayout.addSpacing(16)
        self.uvcFfmpegPathCard.setVisible(False)

        self.uvcHwInfoLabel = BodyLabel("—")
        self.uvcQueryBtn = PushButton("Query")
        self.uvcQueryBtn.setFixedWidth(90)
        self.uvcHwInfoCard = SettingCard(
            FluentIcon.INFO,
            "Device Resolution & FPS",
            "Actual values reported by the driver",
            self.uvcGroup
        )
        self.uvcHwInfoCard.hBoxLayout.addWidget(self.uvcHwInfoLabel, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcHwInfoCard.hBoxLayout.addWidget(self.uvcQueryBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcHwInfoCard.hBoxLayout.addSpacing(16)

        self.uvcRefreshResolutionBtn = PushButton("Refresh Device")
        self.uvcRefreshResolutionBtn.setFixedWidth(110)
        self.uvcRefreshResolutionCard = SettingCard(
            FluentIcon.SYNC,
            "Refresh Device",
            "Re-scan connected UVC devices and their supported resolutions/FPS",
            self.uvcGroup
        )
        self.uvcRefreshResolutionCard.hBoxLayout.addWidget(self.uvcRefreshResolutionBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.uvcRefreshResolutionCard.hBoxLayout.addSpacing(16)

        # === NDI ===
        self.ndiGroup = SettingCardGroup("NDI", self.scrollWidget)

        self.ndiSourceCombo = ComboBox()
        self.ndiSourceCombo.setMinimumWidth(240)
        self.ndiSourceCard = SettingCard(
            FluentIcon.CAMERA,
            "NDI Stream",
            "Select the NDI source to capture",
            self.ndiGroup
        )
        self.ndiSourceCard.hBoxLayout.addWidget(self.ndiSourceCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.ndiSourceCard.hBoxLayout.addSpacing(16)

        self.ndiRefreshBtn = PushButton(t("refresh"))
        self.ndiRefreshBtn.setFixedWidth(80)
        self.ndiRefreshCard = SettingCard(
            FluentIcon.SYNC,
            "Refresh NDI Streams",
            "",
            self.ndiGroup
        )
        self.ndiRefreshCard.hBoxLayout.addWidget(self.ndiRefreshBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.ndiRefreshCard.hBoxLayout.addSpacing(16)

        self.ndiBandwidthCombo = ComboBox()
        self.ndiBandwidthCombo.addItems(["Highest", "Lowest"])
        self.ndiBandwidthCombo.setMinimumWidth(120)
        self.ndiBandwidthCard = SettingCard(
            FluentIcon.SPEED_HIGH,
            "NDI Bandwidth",
            "Receive bandwidth for the NDI stream",
            self.ndiGroup
        )
        self.ndiBandwidthCard.hBoxLayout.addWidget(self.ndiBandwidthCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.ndiBandwidthCard.hBoxLayout.addSpacing(16)

        self.ndiHwInfoLabel = BodyLabel("—")
        self.ndiRefreshInfoBtn = PushButton("Refresh Info")
        self.ndiRefreshInfoBtn.setFixedWidth(100)
        self.ndiHwInfoCard = SettingCard(
            FluentIcon.INFO,
            "Stream Resolution & FPS",
            "Actual values from the active NDI source",
            self.ndiGroup
        )
        self.ndiHwInfoCard.hBoxLayout.addWidget(self.ndiHwInfoLabel, 0, Qt.AlignmentFlag.AlignRight)
        self.ndiHwInfoCard.hBoxLayout.addWidget(self.ndiRefreshInfoBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.ndiHwInfoCard.hBoxLayout.addSpacing(16)

        # === UDP Stream ===
        self.udpGroup = SettingCardGroup("UDP Stream", self.scrollWidget)

        local_ips = list(_local_ips_cache or [])          # filled in by a worker right after construction
        system_ip_text = ", ".join(local_ips) if local_ips else "—"
        self.udpSystemIpCard = SettingCard(
            FluentIcon.WIFI,
            "System IP Address",
            f"Stream to: {system_ip_text}",
            self.udpGroup
        )

        self.udpBindIpCombo = ComboBox()
        bind_ip_options = ["0.0.0.0"] + local_ips
        self.udpBindIpCombo.addItems(bind_ip_options)
        self.udpBindIpCombo.setMinimumWidth(160)
        self.udpBindIpCard = SettingCard(
            FluentIcon.GLOBE,
            "Bind IP",
            "Listen on a specific interface, or 0.0.0.0 for all",
            self.udpGroup
        )
        self.udpBindIpCard.hBoxLayout.addWidget(self.udpBindIpCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.udpBindIpCard.hBoxLayout.addSpacing(16)

        self.udpPortCard = SliderSpinCard(
            FluentIcon.CONNECT,
            "UDP Port",
            1, 65535,
            suffix="",
            description="",
            parent=self.udpGroup
        )

        self.udpRefreshBtn = PushButton(t("refresh"))
        self.udpRefreshBtn.setFixedWidth(80)
        self.udpRefreshCard = SettingCard(
            FluentIcon.SYNC,
            "Restart Receiver",
            "Stop and re-bind the UDP socket",
            self.udpGroup
        )
        self.udpRefreshCard.hBoxLayout.addWidget(self.udpRefreshBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.udpRefreshCard.hBoxLayout.addSpacing(16)

        # Dedicated second UDP stream for the HUD strip — for a 2PC/OBS setup
        # where the main UDP stream above is itself already a small center
        # crop (e.g. a 640x640/320x320 aim FOV) that doesn't include the HUD
        # region. When enabled, a second udp_stream_filter OBS filter
        # instance (its own crop rect, its own target port, stacked on the
        # same source) sends the HUD strip here instead.
        self.hudUdpEnabledCard = SwitchSettingCard(
            FluentIcon.WIFI,
            "HUD UDP Stream",
            "Read the HUD strip from its own UDP stream/port instead of the "
            "main capture frame above — needed when the main UDP stream is "
            "itself a centre crop that excludes the HUD",
            parent=self.udpGroup,
        )

        self.hudUdpPortCard = SliderSpinCard(
            FluentIcon.CONNECT,
            "HUD UDP Port",
            1, 65535,
            suffix="",
            description="Port a second udp_stream_filter OBS instance sends the HUD-crop stream to",
            parent=self.udpGroup,
        )

        # Dedicated UDP stream for OCR1 (V1 weapon-name reader): the OBS
        # "UDP Stream (Weapon HUD)" filter sends the weapon text crop here.
        self.ocrUdpEnabledCard = SwitchSettingCard(
            FluentIcon.WIFI,
            "OCR UDP Stream",
            "Read the weapon text for OCR from its own UDP stream/port "
            "(OBS \"UDP Stream (Weapon HUD)\" filter) instead of cropping the capture frame",
            parent=self.udpGroup,
        )

        self.ocrUdpPortCard = SliderSpinCard(
            FluentIcon.CONNECT,
            "OCR UDP Port",
            1, 65535,
            suffix="",
            description="Port the Weapon HUD filter sends its OCR crop to (default 5602)",
            parent=self.udpGroup,
        )

        # === Preview ===
        self.previewGroup = SettingCardGroup(t("preview_group", "Preview"), self.scrollWidget)

        self.uvcPreviewCard = SwitchSettingCard(
            FluentIcon.VIEW,
            "Capture Preview Stream",
            _PREVIEW_DESC,
            parent=self.previewGroup
        )

        self.previewCropCard = SwitchSettingCard(
            FluentIcon.ZOOM_IN,
            t("preview_crop_label"),
            t("preview_crop_desc"),
            parent=self.previewGroup
        )

        self.uvcAlwaysOnTopCard = SwitchSettingCard(
            FluentIcon.PIN,
            "Always On Top",
            "",
            parent=self.previewGroup
        )

        self.previewFpsCapSegment = SegmentedWidget()
        self.previewFpsCapSegment.addItem(routeKey='uncapped', text="None")
        self.previewFpsCapSegment.addItem(routeKey='30',       text="30 FPS")
        self.previewFpsCapSegment.addItem(routeKey='60',       text="60 FPS")
        self.previewFpsCapSegment.setCurrentItem('60')
        self.previewFpsCapCard = SettingCard(
            FluentIcon.SPEED_HIGH,
            "Preview FPS Cap",
            "",
            self.previewGroup
        )
        self.previewFpsCapCard.hBoxLayout.addWidget(self.previewFpsCapSegment, 0, Qt.AlignmentFlag.AlignRight)
        self.previewFpsCapCard.hBoxLayout.addSpacing(16)

        # === Active Weapon (2nd Inference) ===
        self.ocrGroup = SettingCardGroup(t("ocr_inferred_text", "Active Weapon"), self.scrollWidget)

        self.ocrFpsCard = SliderSpinCard(
            FluentIcon.SPEED_HIGH,
            "OCR Capture FPS",
            1, 10,
            suffix=" FPS",
            description="How often OCR runs — lower values reduce CPU load",
            parent=self.ocrGroup
        )

        self.ocrScanBtn = PushButton("Scan ROI")
        self.ocrScanBtn.setFixedWidth(140)
        self.ocrScanCard = SettingCard(
            FluentIcon.SEARCH,
            "Scan ROI",
            "Run OCR on the fixed region once and update the ROI preview",
            self.ocrGroup
        )
        self.ocrScanCard.hBoxLayout.addWidget(self.ocrScanBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.ocrScanCard.hBoxLayout.addSpacing(16)

        self.ocrResultLabel = BodyLabel("—")
        self.ocrResultLabel.setWordWrap(False)      # a wrapped value was clipped by the fixed-height row
        self.ocrResultCard = SettingCard(
            FluentIcon.DOCUMENT,
            t("ocr_result_title", "Detected"),
            "",
            self.ocrGroup
        )
        self.ocrResultCard.hBoxLayout.addWidget(self.ocrResultLabel, 1, Qt.AlignmentFlag.AlignRight)
        self.ocrResultCard.hBoxLayout.addSpacing(16)

        # Held Weapon: only the held weapon + optic from the OCR1 weapon state (v1_ocr only).
        self.smartDetectedLabel = BodyLabel("\u2014")
        self.smartDetectedLabel.setWordWrap(False)
        self.smartDetectedCard = SettingCard(
            FluentIcon.ACCEPT,
            t("smart_detected_title", "Held Weapon"),
            t("smart_detected_desc", "Held weapon and optic, matched against your weapon profiles"),
            self.ocrGroup
        )
        self.smartDetectedCard.hBoxLayout.addWidget(self.smartDetectedLabel, 1, Qt.AlignmentFlag.AlignRight)
        self.smartDetectedCard.hBoxLayout.addSpacing(16)

        # Categorized weapon/fire-mode/attachment status — only shown for
        # second_inference_mode == 'v2_onnx' (see _refreshOcrDisplay); hidden
        # otherwise, with ocrResultCard's plain text line shown in its place.
        self.weaponStatusWidget = _WeaponStatusPanel(self)
        self._setGroupVisible(self.weaponStatusWidget, False)

        self._ocrRefreshTimer = QTimer(self)
        self._ocrRefreshTimer.setInterval(500)
        self._ocrRefreshTimer.timeout.connect(self._refreshOcrDisplay)
        self._ocrRefreshTimer.start()

    # ──────────────────────────────────────────────
    # Layout
    # ──────────────────────────────────────────────

    def _initLayout(self):
        # Segmented tab: "Capture" (every group below) | "Data Collection" (core/data_collection.py).
        self.viewSwitchRow = QFrame(self.scrollWidget)
        _row = QHBoxLayout(self.viewSwitchRow)
        _row.setContentsMargins(0, 0, 0, 4)
        self.viewSegment = SegmentedWidget(self.viewSwitchRow)
        self.viewSegment.addItem(routeKey='capture', text=t("dc_tab_capture", "Capture"))
        self.viewSegment.addItem(routeKey='data', text=t("dc_tab_data", "Data Collection"))
        self.viewSegment.setCurrentItem('capture')
        _row.addWidget(self.viewSegment, 0, Qt.AlignmentFlag.AlignLeft)
        _row.addStretch(1)
        self.addContent(self.viewSwitchRow)

        self.captureGroup.addSettingCard(self.screenshotMethodCard)
        self.captureGroup.addSettingCard(self.screenshotIntervalCard)
        self.addContent(self.captureGroup)

        self.uvcGroup.addSettingCard(self.uvcCaptureMethodCard)
        self.uvcGroup.addSettingCard(self.uvcEngineCard)
        self.uvcGroup.addSettingCard(self.uvcDeviceCard)
        self.uvcGroup.addSettingCard(self.uvcResolutionCard)
        self.uvcGroup.addSettingCard(self.uvcFpsCard)
        self.uvcGroup.addSettingCard(self.uvcVideoFormatCard)
        self.uvcGroup.addSettingCard(self.uvcCropModeCard)
        self.uvcGroup.addSettingCard(self.uvcFfmpegPathCard)
        self.uvcGroup.addSettingCard(self.uvcHwInfoCard)
        self.uvcGroup.addSettingCard(self.uvcRefreshResolutionCard)
        self.addContent(self.uvcGroup)
        self._setGroupVisible(self.uvcGroup, False)

        self.ndiGroup.addSettingCard(self.ndiSourceCard)
        self.ndiGroup.addSettingCard(self.ndiRefreshCard)
        self.ndiGroup.addSettingCard(self.ndiBandwidthCard)
        self.ndiGroup.addSettingCard(self.ndiHwInfoCard)
        self.addContent(self.ndiGroup)
        self._setGroupVisible(self.ndiGroup, False)

        self.udpGroup.addSettingCard(self.udpSystemIpCard)
        self.udpGroup.addSettingCard(self.udpBindIpCard)
        self.udpGroup.addSettingCard(self.udpPortCard)
        self.udpGroup.addSettingCard(self.udpRefreshCard)
        self.udpGroup.addSettingCard(self.hudUdpEnabledCard)
        self.udpGroup.addSettingCard(self.hudUdpPortCard)
        self.udpGroup.addSettingCard(self.ocrUdpEnabledCard)
        self.udpGroup.addSettingCard(self.ocrUdpPortCard)
        self.addContent(self.udpGroup)
        self._setGroupVisible(self.udpGroup, False)

        self.previewGroup.addSettingCard(self.uvcPreviewCard)
        self.previewGroup.addSettingCard(self.previewCropCard)
        self.previewGroup.addSettingCard(self.uvcAlwaysOnTopCard)
        self.previewGroup.addSettingCard(self.previewFpsCapCard)
        self.addContent(self.previewGroup)
        self._setGroupVisible(self.previewGroup, False)

        self.ocrGroup.addSettingCard(self.ocrFpsCard)
        self.ocrGroup.addSettingCard(self.ocrScanCard)
        self.ocrGroup.addSettingCard(self.ocrResultCard)
        self.ocrGroup.addSettingCard(self.smartDetectedCard)
        self.addContent(self.ocrGroup)
        self.addContent(self.weaponStatusWidget)

        self.addContent(self.dataView.group)
        self.addContent(self.dataView.statusGroup)
        self.dataView.group.setVisible(False)
        self.dataView.statusGroup.setVisible(False)

        self.scrollLayout.addStretch(1)

    # ──────────────────────────────────────────────
    # Signal connections
    # ──────────────────────────────────────────────

    def _markAdvancedCards(self):
        """Fine-tuning cards that only show with the global "Show advanced settings" switch
        (components/advanced.py). Their values are never touched; the page's own visibility
        rules keep working underneath."""
        self.markAdvancedAttrs(*"""
uvcEngineCard uvcCropModeCard uvcFfmpegPathCard hudUdpEnabledCard hudUdpPortCard
            ocrUdpEnabledCard ocrUdpPortCard
            previewCropCard uvcAlwaysOnTopCard previewFpsCapCard ocrFpsCard
            """.split())
        self.markAdvanced(*[getattr(self.dataView, n) for n in self.dataView.advancedCards])

    def _connectSignals(self):
        self.screenshotMethodCombo.currentTextChanged.connect(self._onScreenshotMethodChanged)
        self.screenshotIntervalCard.valueChanged.connect(self._onScreenshotIntervalChanged)
        self.uvcDeviceCombo.currentTextChanged.connect(self._onUvcDeviceChanged)
        self.uvcResolutionCombo.currentTextChanged.connect(self._onUvcResolutionChanged)
        self.uvcRefreshResolutionBtn.clicked.connect(self._startUvcProbe)
        self.uvcFpsCombo.currentTextChanged.connect(self._onUvcFpsChanged)
        self.uvcCaptureMethodCombo.currentTextChanged.connect(self._onUvcCaptureMethodChanged)
        self.uvcEngineCombo.currentIndexChanged.connect(self._onUvcEngineChanged)
        self.uvcVideoFormatCombo.currentTextChanged.connect(self._onUvcVideoFormatChanged)
        self.uvcFfmpegPathEdit.editingFinished.connect(self._onUvcFfmpegPathChanged)
        self.uvcCropModeCombo.currentTextChanged.connect(self._onUvcCropModeChanged)
        self.uvcQueryBtn.clicked.connect(self._queryUvcHwInfo)
        self.ndiRefreshInfoBtn.clicked.connect(self._refreshNdiHwInfo)
        self.uvcPreviewCard.checkedChanged.connect(self._onUvcPreviewChanged)
        self.previewCropCard.checkedChanged.connect(self._onPreviewCropChanged)
        self.uvcAlwaysOnTopCard.checkedChanged.connect(self._onAlwaysOnTopChanged)
        self.previewFpsCapSegment.currentItemChanged.connect(self._onPreviewFpsCapChanged)
        self.ndiSourceCombo.currentTextChanged.connect(self._onNdiSourceChanged)
        self.ndiRefreshBtn.clicked.connect(lambda: self._refreshNdiSources(force_reconnect=True))
        self.ndiBandwidthCombo.currentTextChanged.connect(self._onNdiBandwidthChanged)
        self.udpBindIpCombo.currentTextChanged.connect(self._onUdpBindIpChanged)
        self.udpPortCard.valueChanged.connect(self._onUdpPortChanged)
        self.udpRefreshBtn.clicked.connect(self._onUdpRefreshClicked)
        self.hudUdpEnabledCard.checkedChanged.connect(self._onHudUdpEnabledChanged)
        self.hudUdpPortCard.valueChanged.connect(self._onHudUdpPortChanged)
        self.ocrUdpEnabledCard.checkedChanged.connect(self._onOcrUdpEnabledChanged)
        self.ocrUdpPortCard.valueChanged.connect(self._onOcrUdpPortChanged)
        self.ocrFpsCard.valueChanged.connect(self._onOcrFpsChanged)
        self.ocrScanBtn.clicked.connect(self._onOcrScanClicked)
        self.viewSegment.currentItemChanged.connect(self._onViewChanged)

    # ──────────────────────────────────────────────
    # Config load
    # ──────────────────────────────────────────────

    def _loadFromConfig(self, devices: bool = True):
        """Copy Config into the widgets. devices=False (the 1 s refresh)
        skips the UVC probe and NDI discovery and leaves the UVC device /
        resolution lists in place, only selecting the configured entry."""
        if not self._config:
            return
        self._isLoadingConfig = True
        try:
            screenshot_methods = ["mss", "dxcam", "uvc", "ndi", "udp"]
            screenshot_method = getattr(self._config, 'screenshot_method', 'mss')
            if screenshot_method in screenshot_methods:
                self.screenshotMethodCombo.setCurrentIndex(screenshot_methods.index(screenshot_method))

            screenshot_interval = float(
                getattr(self._config, 'screenshot_interval',
                        getattr(self._config, 'detect_interval', 0.01)) or 0.01
            )
            capture_fps = max(10, min(1000, round(1.0 / screenshot_interval)))
            self.screenshotIntervalCard.setValue(capture_fps)

            _device_index = int(getattr(self._config, 'uvc_device_index', 0))
            # Seed synchronously with the configured value so the combo
            # shows something immediately; _startUvcProbeDelayed() (below,
            # for screenshot_method == 'uvc') enriches it with the full
            # enumerated device list in the background and preserves this
            # selection once it arrives (see _onUvcProbeResult).
            if devices:
                self.uvcDeviceCombo.blockSignals(True)
                self.uvcDeviceCombo.clear()
                self.uvcDeviceCombo.addItem(f"Device {_device_index}", userData=_device_index)
                self.uvcDeviceCombo.blockSignals(False)
            else:
                self._selectComboData(self.uvcDeviceCombo, _device_index, f"Device {_device_index}")
            _capture_method = str(getattr(self._config, 'uvc_capture_method', 'msmf'))
            self.uvcCaptureMethodCombo.setCurrentText(_capture_method)
            _engine = saved_engine(self._config)
            self.uvcEngineCombo.blockSignals(True)
            self.uvcEngineCombo.setCurrentIndex(ENGINES.index(_engine))
            self.uvcEngineCombo.blockSignals(False)
            self.uvcVideoFormatCombo.setCurrentText(str(getattr(self._config, 'uvc_video_format', 'mjpeg')).upper())
            self.uvcFfmpegPathEdit.setText(str(getattr(self._config, 'uvc_ffmpeg_path', '') or ''))
            self.uvcCropModeCombo.setCurrentText(
                'Fixed (centered)' if str(getattr(self._config, 'uvc_crop_mode', 'dynamic')).lower() == 'fixed'
                else 'Dynamic'
            )
            self._updateDshowControlsVisibility(_capture_method)
            resolution_text = (
                f"{getattr(self._config, 'uvc_width', self._config.width)}"
                f"x{getattr(self._config, 'uvc_height', self._config.height)}")
            if not devices:
                self._selectComboText(self.uvcResolutionCombo, resolution_text)
            elif screenshot_method == 'uvc':
                # Seed synchronously with the configured value so the combo
                # shows something immediately; _startUvcProbeDelayed()
                # enriches it with the full supported list in the background
                # (after giving the live backend's own reinit a head start —
                # see its docstring) and preserves this selection (via
                # currentText()) once it arrives.
                self.uvcResolutionCombo.blockSignals(True)
                self.uvcResolutionCombo.clear()
                self.uvcResolutionCombo.addItem(resolution_text)
                self.uvcResolutionCombo.blockSignals(False)
                self._startUvcProbeDelayed()
            else:
                self.uvcResolutionCombo.blockSignals(True)
                self.uvcResolutionCombo.clear()
                self.uvcResolutionCombo.addItem(resolution_text)
                self.uvcResolutionCombo.blockSignals(False)
            self.uvcFpsCombo.setCurrentText(str(int(getattr(self._config, 'uvc_fps', 60))))
            self.uvcPreviewCard.setChecked(bool(getattr(self._config, 'uvc_show_window', True)))
            self.previewCropCard.setChecked(bool(getattr(self._config, 'preview_crop_to_detection', False)))
            self.uvcAlwaysOnTopCard.setChecked(bool(getattr(self._config, 'uvc_always_on_top', True)))
            _cap_key = {0: 'uncapped', 30: '30', 60: '60'}.get(
                getattr(self._config, 'preview_fps_cap', 0), 'uncapped'
            )
            self.previewFpsCapSegment.setCurrentItem(_cap_key)

            ndi_source = str(getattr(self._config, 'ndi_source_name', '')).strip()
            if not devices:
                if ndi_source:
                    self._selectComboData(self.ndiSourceCombo, ndi_source, ndi_source)
            elif screenshot_method == 'ndi':
                self._refreshNdiSources()
                if ndi_source:
                    idx = self.ndiSourceCombo.findText(ndi_source)
                    if idx < 0:
                        self.ndiSourceCombo.addItem(ndi_source)
                        idx = self.ndiSourceCombo.findText(ndi_source)
                    if idx >= 0:
                        self.ndiSourceCombo.setCurrentIndex(idx)
            else:
                self.ndiSourceCombo.blockSignals(True)
                self.ndiSourceCombo.clear()
                if ndi_source:
                    self.ndiSourceCombo.addItem(ndi_source)
                self.ndiSourceCombo.blockSignals(False)
            ndi_bw = str(getattr(self._config, 'ndi_bandwidth', 'highest')).capitalize()
            self.ndiBandwidthCombo.setCurrentText(ndi_bw if ndi_bw in ("Highest", "Lowest") else "Highest")

            udp_bind_ip = str(getattr(self._config, 'udp_bind_ip', '0.0.0.0'))
            idx = self.udpBindIpCombo.findText(udp_bind_ip)
            if idx >= 0:
                self.udpBindIpCombo.setCurrentIndex(idx)
            self.udpPortCard.setValue(int(getattr(self._config, 'udp_bind_port', 5600)))
            self.hudUdpEnabledCard.setChecked(bool(getattr(self._config, 'hud_udp_enabled', False)))
            self.hudUdpPortCard.setValue(int(getattr(self._config, 'hud_udp_bind_port', 5601)))
            self.ocrUdpEnabledCard.setChecked(bool(getattr(self._config, 'ocr_udp_enabled', False)))
            self.ocrUdpPortCard.setValue(int(getattr(self._config, 'ocr_udp_bind_port', 5602)))

            self.ocrFpsCard.setValue(int(getattr(self._config, 'second_inference_fps', 2)))

            self._updateCaptureControlsVisibility(screenshot_method)
            self._updateWeaponDetectVisibility()
            self.dataView.load(self._config)
        finally:
            self._isLoadingConfig = False

    # ──────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────

    @staticmethod
    def _selectComboData(combo, data, label):
        """Select the item whose data (or text) is `data`, adding it if it's
        missing — without clearing the list or emitting change signals."""
        for i in range(combo.count()):
            if combo.itemData(i) == data or combo.itemText(i) == str(data):
                if i != combo.currentIndex():
                    combo.blockSignals(True)
                    combo.setCurrentIndex(i)
                    combo.blockSignals(False)
                return
        combo.blockSignals(True)
        combo.addItem(label, userData=data)
        combo.setCurrentIndex(combo.count() - 1)
        combo.blockSignals(False)

    @staticmethod
    def _selectComboText(combo, text):
        idx = combo.findText(text)
        combo.blockSignals(True)
        if idx < 0:
            combo.addItem(text)
            idx = combo.count() - 1
        if idx != combo.currentIndex():
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _updateWeaponDetectVisibility(self):
        """Show only what the chosen weapon-detection method uses (display only, no config writes).

        off      -> no Active Weapon group / ROI preview at all
        v1_ocr   -> OCR rate, Scan ROI, detected text, ROI preview
        v2_onnx  -> the above plus the categorized status board and the HUD UDP stream options
        """
        cfg = self._config
        mode = getattr(cfg, 'second_inference_mode', 'off') if cfg else 'off'
        active = mode in ('v1_ocr', 'v2_onnx')
        hud_udp = bool(getattr(cfg, 'hud_udp_enabled', False)) if cfg else False
        self._setGroupVisible(self.ocrGroup, active)
        if active != getattr(self, '_roiActiveShown', None):
            self._roiActiveShown = active              # the ROI preview section follows weapon detection
            win = self.window()
            if hasattr(win, 'updatePreviewPanelVisibility'):
                win.updatePreviewPanelVisibility()
        if not active:
            self._setGroupVisible(self.weaponStatusWidget, False)
        self.hudUdpEnabledCard.setVisible(mode == 'v2_onnx')
        self.hudUdpPortCard.setVisible(mode == 'v2_onnx' and hud_udp)
        ocr_udp = bool(getattr(cfg, 'ocr_udp_enabled', False)) if cfg else False
        self.ocrUdpEnabledCard.setVisible(mode == 'v1_ocr')
        self.ocrUdpPortCard.setVisible(mode == 'v1_ocr' and ocr_udp)
        # Weapon scans no longer depend on this switch (the preview frame is always produced on demand).
        preview_on = bool(getattr(cfg, 'uvc_show_window', True)) if cfg else True
        self.uvcPreviewCard.contentLabel.setText(_PREVIEW_DESC)
        # The preview's own options only exist while the preview is on (hidden, values kept).
        for card in (self.previewCropCard, self.uvcAlwaysOnTopCard, self.previewFpsCapCard):
            card.setVisible(preview_on)

    def _updateCaptureControlsVisibility(self, screenshot_method):
        is_uvc = (screenshot_method == "uvc")
        is_ndi = (screenshot_method == "ndi")
        is_udp = (screenshot_method == "udp")
        self._setGroupVisible(self.uvcGroup, is_uvc)
        self._setGroupVisible(self.ndiGroup, is_ndi)
        self._setGroupVisible(self.udpGroup, is_udp)
        self._setGroupVisible(self.previewGroup, is_uvc or is_ndi or is_udp)
        self._notifyInferenceFovFollow(screenshot_method)

    def _notifyInferenceFovFollow(self, method):
        try:
            win = self.window()
            if hasattr(win, 'inferenceInterface'):
                win.inferenceInterface._applyScreenshotMethodEffect(method)
        except Exception:
            pass

    def _startUvcProbeDelayed(self, delay_ms: int = 1500):
        """Schedule _startUvcProbe() after a delay instead of firing it immediately.

        Every caller of this (switching TO uvc, loading a config with uvc
        active, changing device/resolution/capture-method) also changes a
        field _uvc_signature() watches, which makes the AI loop's
        _capture_worker (polling every ~0.5s) reinitialize UVCCapture and
        open ITS OWN handle to the same device around the same moment. Two
        cv2.VideoCapture opens racing for the same device at the same time
        is exactly the contention this session's earlier UVC fix was meant
        to avoid — starting the probe immediately reintroduced it at the
        single most common trigger (switching to UVC in the first place):
        observed as a many-second stall before UVCCapture.__init__()
        completes, the driver failing to negotiate MJPEG (logged as "FOURCC
        MJPG not accepted"), and even a spurious extra reinit once the
        contention resolves. Delaying the probe's own competing handle-open
        past the live backend's ~0.5s reinit window fixes the worst of it;
        this doesn't apply to the explicit "Refresh" button, which fires on
        a presumably-already-stable backend.
        """
        QTimer.singleShot(delay_ms, self._startUvcProbe)

    def _startUvcProbe(self):
        """Kick off a background enumeration of supported UVC resolutions/FPS.

        Replaces the old synchronous _refreshUvcResolutions()/_refreshUvcFps()
        pair — both opened a competing cv2.VideoCapture to the live device on
        the Qt main thread, freezing the UI and risking driver-level
        contention with the AI loop's live capture handle. This still opens
        a second handle (unavoidable — enumeration must try many
        resolutions/FPS values, not just read the current one), but now off
        the GUI thread, and superseded results are discarded via the
        generation counter rather than racing to update the combos.
        """
        if not self._config:
            return
        # A probe scheduled via _startUvcProbeDelayed() can still fire after
        # the user has since switched away from 'uvc' (e.g. to 'udp') — the
        # QTimer doesn't know the method changed in the meantime. Check the
        # CURRENT config here (not at schedule time) so a stale timer is a
        # no-op instead of opening a competing device handle for a backend
        # that isn't even active anymore.
        if str(getattr(self._config, 'screenshot_method', '')).lower() != 'uvc':
            return
        # Never let two probes race the same device concurrently. This isn't
        # just about wasted work — cv2.VideoCapture(DSHOW) isn't safe to open
        # from two threads at once (DirectShow/COM apartment-threading), and
        # on some driver stacks concurrent opens have caused a native access
        # violation that crashes the whole process, bypassing every Python
        # try/except in the probe path. Reassigning self._uvc_probe_worker
        # here does NOT stop an in-flight worker's run() — so skip starting
        # a new one outright rather than relying on the generation counter
        # (which only discards a stale *result*, not a stale *in-flight
        # open*).
        if self._uvcProbeBusy():
            return
        self._uvc_probe_generation += 1
        generation = self._uvc_probe_generation
        device = int(getattr(self._config, 'uvc_device_index', 0))
        method = str(getattr(self._config, 'uvc_capture_method', 'msmf'))
        width = int(getattr(self._config, 'uvc_width', 1920))
        height = int(getattr(self._config, 'uvc_height', 1080))
        logger.info(f"[Capture][UVC] Probing supported resolutions/FPS (device={device}, method={method})...")
        worker = _UvcProbeWorker(generation, device, method, width, height)   # no parent: the registry frees it
        worker.resultReady.connect(self._onUvcProbeResult)
        self._uvc_probe_worker = worker
        track_worker(worker).start()

    def _uvcProbeBusy(self) -> bool:
        worker = self._uvc_probe_worker
        if worker is None:
            return False
        try:
            return worker.isRunning()
        except RuntimeError:                       # finished and already deleted
            self._uvc_probe_worker = None
            return False

    def _onUvcProbeResult(self, generation, resolutions, fps_list, device_names=None):
        if generation != self._uvc_probe_generation:
            return  # superseded by a newer probe (device/resolution changed again)
        logger.info(f"[Capture][UVC] Found {len(resolutions)} supported resolution(s): {resolutions}")
        logger.info(f"[Capture][UVC] Supported FPS: {fps_list}")

        device_names = device_names or []
        configured_index = int(getattr(self._config, 'uvc_device_index', 0)) if self._config else 0
        self.uvcDeviceCombo.blockSignals(True)
        self.uvcDeviceCombo.clear()
        if device_names:
            for i, name in enumerate(device_names):
                self.uvcDeviceCombo.addItem(name, userData=i)
        else:
            # No enumeration available (pygrabber/comtypes not installed) —
            # fall back to plain numeric slots so uvc_device_index can still
            # be picked for dshow/msmf/any.
            for i in range(8):
                self.uvcDeviceCombo.addItem(f"Device {i}", userData=i)
        select_idx = -1
        for i in range(self.uvcDeviceCombo.count()):
            if self.uvcDeviceCombo.itemData(i) == configured_index:
                select_idx = i
                break
        if select_idx < 0 and configured_index >= self.uvcDeviceCombo.count():
            self.uvcDeviceCombo.addItem(f"Device {configured_index}", userData=configured_index)
            select_idx = self.uvcDeviceCombo.count() - 1
        if select_idx >= 0:
            self.uvcDeviceCombo.setCurrentIndex(select_idx)
        self.uvcDeviceCombo.blockSignals(False)

        current_text = self.uvcResolutionCombo.currentText().strip()
        self.uvcResolutionCombo.blockSignals(True)
        self.uvcResolutionCombo.clear()
        if resolutions:
            for width, height in resolutions:
                self.uvcResolutionCombo.addItem(f"{width}x{height}")
        else:
            # Enumeration found nothing (device unreachable, or the driver
            # didn't accept any of the probed resolutions) — offer the
            # common presets plus the currently configured value so the
            # combo isn't left with just one arbitrary entry.
            fallback = f"{int(getattr(self._config, 'uvc_width', 1920))}x{int(getattr(self._config, 'uvc_height', 1080))}"
            for preset in ("1280x720", "1920x1080", "2560x1440"):
                self.uvcResolutionCombo.addItem(preset)
            if self.uvcResolutionCombo.findText(fallback) < 0:
                self.uvcResolutionCombo.addItem(fallback)
        # Whatever the probe/fallback found, it's still a guess (driver
        # capability enumeration can be unreliable — e.g. virtual cameras
        # like "OBS Virtual Camera" accept any requested cv2.set() value
        # without validating it, so the cv2 fallback path can report
        # candidates that were never real). The live backend's own already-
        # negotiated resolution (uvc_actual_width/height, published by
        # UVCCapture.__init__ from its actual open handle) is ground truth —
        # always make sure it's a selectable option, even if the probe
        # missed it entirely.
        actual_w = int(getattr(self._config, 'uvc_actual_width', 0) or 0)
        actual_h = int(getattr(self._config, 'uvc_actual_height', 0) or 0)
        if actual_w > 0 and actual_h > 0:
            actual_text = f"{actual_w}x{actual_h}"
            if self.uvcResolutionCombo.findText(actual_text) < 0:
                self.uvcResolutionCombo.addItem(actual_text)
            if not current_text:
                current_text = actual_text
        if current_text:
            idx = self.uvcResolutionCombo.findText(current_text)
            if idx >= 0:
                self.uvcResolutionCombo.setCurrentIndex(idx)
        self.uvcResolutionCombo.blockSignals(False)

        fps_list = list(fps_list) if fps_list else [30, 60, 120, 144, 165, 240]
        # Same reasoning as the resolution list above — always include the
        # live backend's actually-negotiated FPS (uvc_actual_fps) so the
        # combo can't miss the one value we already know for certain works.
        actual_fps = int(round(float(getattr(self._config, 'uvc_actual_fps', 0) or 0)))
        if actual_fps > 0 and actual_fps not in fps_list:
            fps_list.append(actual_fps)
            fps_list.sort()
        current_fps = self.uvcFpsCombo.currentText()
        if not current_fps and actual_fps > 0:
            current_fps = str(actual_fps)
        self.uvcFpsCombo.blockSignals(True)
        self.uvcFpsCombo.clear()
        for fps in fps_list:
            self.uvcFpsCombo.addItem(str(fps))
        idx = self.uvcFpsCombo.findText(current_fps)
        if idx >= 0:
            self.uvcFpsCombo.setCurrentIndex(idx)
        self.uvcFpsCombo.blockSignals(False)

    def _refreshNdiSources(self, force_reconnect: bool = False):
        """Re-discover NDI sources. Reconnects the stream only when the
        selected source changed, or when asked (the Refresh button)."""
        if not self._config:
            return
        logger.info("[Capture][NDI] Refreshing available NDI sources...")
        try:
            from core.screen_capture import list_available_ndi_source_details
            source_details = list_available_ndi_source_details()
        except Exception as exc:
            logger.warning("[Capture][NDI] Source discovery failed: %s", exc)
            source_details = []
        logger.info(f"[Capture][NDI] Found {len(source_details)} source(s): "
              f"{[d.get('name', '') for d in source_details]}")
        current_name = self.ndiSourceCombo.currentData()
        if not isinstance(current_name, str):
            current_name = self.ndiSourceCombo.currentText().strip()
        configured = str(getattr(self._config, 'ndi_source_name', '')).strip()
        self.ndiSourceCombo.blockSignals(True)
        self.ndiSourceCombo.clear()
        known_names: set = set()
        for detail in source_details:
            name = str(detail.get('name', '')).strip()
            if not name:
                continue
            label = str(detail.get('label', '')).strip() or name
            self.ndiSourceCombo.addItem(label, name)
            known_names.add(name)
        if configured and configured not in known_names:
            self.ndiSourceCombo.addItem(f"{configured} (Unknown @ Unknown fps)", configured)
        fallback_name = configured or (current_name if isinstance(current_name, str) else '')
        if fallback_name:
            for i in range(self.ndiSourceCombo.count()):
                data = self.ndiSourceCombo.itemData(i)
                if isinstance(data, str) and data == fallback_name:
                    self.ndiSourceCombo.setCurrentIndex(i)
                    break
        self.ndiSourceCombo.blockSignals(False)

        # After repopulating, grab whichever source is now selected and
        # force a reconnect so the backend switches immediately (~0.5 s).
        selected_name = self.ndiSourceCombo.currentData()
        if not isinstance(selected_name, str) or not selected_name.strip():
            selected_name = self.ndiSourceCombo.currentText().strip()
        if selected_name:
            changed = selected_name != configured
            self._config.ndi_source_name = selected_name
            if changed or force_reconnect:
                self._config.ndi_force_reconnect = True
                logger.info(f"[Capture][NDI] Reconnecting to '{selected_name}'...")

    def _getEmbeddedPythonExe(self) -> str:
        python_exe = os.path.join(src_dir(), "python", "python.exe")
        if os.path.exists(python_exe):
            return python_exe
        return sys.executable

    def _installNdiRuntime(self) -> None:
        """Run the bundled cyndilib installer (a pip install) on a worker thread.

        It used to run on the GUI thread with no timeout: the window and the in-game overlay froze for as long
        as pip took (minutes on a slow link) and a hung installer froze them for good."""
        if self._ndiInstalling:
            return
        script_path = os.path.join(src_dir(), "install_cyndilib.py")
        if not os.path.exists(script_path):
            notify(self, "error", "NDI install failed", f"Missing installer script:\n{script_path}")
            self._refreshNdiSources()
            return
        self._ndiInstalling = True
        notify(self, "info", t("ndi_installing_title", "Installing the NDI runtime"),
               t("ndi_installing_desc", "This can take a minute. Axiom keeps working meanwhile."))
        python_exe = self._getEmbeddedPythonExe()
        run_in_worker(lambda: _run_installer_script(python_exe, script_path),
                      on_done=self._onNdiInstallFinished, on_error=self._onNdiInstallError, name="ndi-installer")

    def _onNdiInstallFinished(self, result) -> None:
        self._ndiInstalling = False
        ok, text, command = result
        if ok:
            if self._config is not None:
                self._config.ndi_installer_ran_once = True
            if text:
                logger.info("[Dependency][NDI][stdout]\n%s", text)
            notify(self, "success", t("ndi_installed_title", "NDI runtime installed"), "")
        else:
            QMessageBox.warning(
                self, "NDI install failed",
                f"Failed command: {command}\n\n{text}\n\nPlease run the installer script manually and try again.")
        self._refreshNdiSources()                  # discovery needs the runtime: run it now that the install is over

    def _onNdiInstallError(self, exc) -> None:
        self._ndiInstalling = False
        logger.warning("[Dependency][NDI] installer could not run: %s", exc)
        notify(self, "error", "NDI install failed", str(exc))
        self._refreshNdiSources()

    # ──────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────

    def _onScreenshotMethodChanged(self, text):
        if self._config:
            self._config.screenshot_method = text
        if not self._isLoadingConfig:
            self._devices_method = str(text).strip().lower()
        if str(text).strip().lower() == 'uvc' and not self._isLoadingConfig:
            self._startUvcProbeDelayed()
        if str(text).strip().lower() == "ndi" and not self._isLoadingConfig:
            has_ran = bool(getattr(self._config, "ndi_installer_ran_once", False))
            if not has_ran:
                self._installNdiRuntime()          # refreshes the sources itself once the install is over
            else:
                # Discovery used to happen on the next 1 s refresh; do it here now.
                self._refreshNdiSources()
        self._updateCaptureControlsVisibility(text)
        main_window = self.window()
        if main_window and hasattr(main_window, 'updatePreviewPanelVisibility'):
            main_window.updatePreviewPanelVisibility()

    def _onScreenshotIntervalChanged(self, value):
        if self._config:
            self._config.screenshot_interval = 1.0 / max(1, value)

    def _onUvcDeviceChanged(self, text):
        if self._config:
            data = self.uvcDeviceCombo.currentData()
            self._config.uvc_device_index = int(data) if data is not None else 0
        self._startUvcProbeDelayed()
        # config.uvc_actual_* only refreshes once the AI loop's live backend
        # hot-swaps to the new device (ai_loop.py's _capture_worker polls for
        # config changes every 0.5s — see reinitialize_if_method_changed()),
        # so give that a moment before reading it; this delay is now purely
        # about staleness, not blocking, since _queryUvcHwInfo() no longer
        # does any device I/O of its own.
        QTimer.singleShot(700, self._queryUvcHwInfo)

    def _onUvcResolutionChanged(self, value):
        if self._config:
            text = str(value).strip().lower()
            if 'x' not in text:
                return
            width_str, height_str = text.split('x', 1)
            try:
                self._config.uvc_width = int(width_str)
                self._config.uvc_height = int(height_str)
            except ValueError:
                return
        self._startUvcProbeDelayed()
        QTimer.singleShot(700, self._queryUvcHwInfo)

    def _onUvcFpsChanged(self, value):
        if self._config:
            try:
                self._config.uvc_fps = int(value)
            except (ValueError, TypeError):
                pass

    def _onUvcCaptureMethodChanged(self, text):
        if self._config:
            self._config.uvc_capture_method = str(text)
        self._updateDshowControlsVisibility(text)
        self._startUvcProbeDelayed()
        QTimer.singleShot(700, self._queryUvcHwInfo)

    def _onUvcEngineChanged(self, index):
        if self._isLoadingConfig or not self._config:
            return
        apply_engine(self._config, ENGINES[index] if 0 <= index < len(ENGINES) else 'opencv')
        self._updateDshowControlsVisibility(self.uvcCaptureMethodCombo.currentText())
        self._startUvcProbeDelayed()

    def _onUvcVideoFormatChanged(self, text):
        if self._config:
            self._config.uvc_video_format = str(text).strip().lower()
        self._startUvcProbeDelayed()
        QTimer.singleShot(700, self._queryUvcHwInfo)

    def _onUvcFfmpegPathChanged(self):
        if self._config:
            self._config.uvc_ffmpeg_path = str(self.uvcFfmpegPathEdit.text()).strip()

    def _onUvcCropModeChanged(self, text):
        if self._config:
            self._config.uvc_crop_mode = 'fixed' if text.strip().lower().startswith('fixed') else 'dynamic'
        # Crop mode is part of _uvc_signature, so this triggers a UVC
        # backend reinit on the capture worker thread (within ~0.5s) that
        # republishes uvc_actual_*. Delay the readout refresh past that so
        # it doesn't just re-show the stale pre-change value.
        QTimer.singleShot(700, self._queryUvcHwInfo)

    def _updateDshowControlsVisibility(self, capture_method_text: str):
        # uvcCropModeCard applies to every capture method and stays visible. The engine
        # choice only exists under 'dshow' (ffmpeg has no MSMF demuxer on Windows, and the
        # native DLL is DirectShow); the FFmpeg path override only for the FFmpeg engine.
        # Nothing here writes config: see core/uvc_engine.py.
        is_dshow = str(capture_method_text).strip().lower() == 'dshow'
        engine = engine_from_config(self._config) if self._config else 'opencv'
        self.uvcEngineCard.setVisible(is_dshow)
        self.uvcFfmpegPathCard.setVisible(is_dshow and engine == 'ffmpeg')
        self._updateVideoFormatOptions(is_v2=(is_dshow and engine == 'native'))

    def _updateVideoFormatOptions(self, is_v2: bool):
        """The native DLL (v2, dshow_capture_native.py) only implements MJPEG/NV12 —
        restrict the combo's items to those two while it is active, so the GUI never offers
        a format that path cannot do. The saved ``uvc_video_format`` is never rewritten
        (core.uvc_engine.effective_video_format() applies the restriction at runtime), so
        leaving the native engine brings the user's original choice back.
        """
        items = [f.upper() for f in video_format_choices('native' if is_v2 else 'opencv')]
        current_items = [self.uvcVideoFormatCombo.itemText(i) for i in range(self.uvcVideoFormatCombo.count())]
        wanted = str(getattr(self._config, 'uvc_video_format', 'mjpeg') or 'mjpeg').upper() if self._config else 'MJPEG'
        if current_items == items:
            return  # already matches — avoid signal churn on every visibility refresh
        self.uvcVideoFormatCombo.blockSignals(True)
        self.uvcVideoFormatCombo.clear()
        self.uvcVideoFormatCombo.addItems(items)
        self.uvcVideoFormatCombo.setCurrentText(wanted if wanted in items else "MJPEG")
        self.uvcVideoFormatCombo.blockSignals(False)

    def _onUvcPreviewChanged(self, checked):
        if self._config:
            self._config.uvc_show_window = bool(checked)
            self._updateWeaponDetectVisibility()
        method = str(getattr(self._config, 'screenshot_method', '?')) if self._config else '?'
        logger.info(f"[Capture][Preview] Preview window {'ENABLED' if checked else 'DISABLED'} "
              f"(method={method}); applies on next capture re-init (~0.5s).")
        win = self.window()
        if hasattr(win, 'updatePreviewPanelVisibility'):
            win.updatePreviewPanelVisibility()

    def _onPreviewCropChanged(self, checked):
        if self._config:
            self._config.preview_crop_to_detection = bool(checked)
        logger.info(f"[Capture][Preview] Crop-to-detection {'ENABLED' if checked else 'DISABLED'}; "
              f"preview window resizes live.")

    def _onAlwaysOnTopChanged(self, checked):
        if self._config:
            self._config.uvc_always_on_top = bool(checked)

    def _onPreviewFpsCapChanged(self, routeKey: str):
        cap = {'uncapped': 0, '30': 30, '60': 60}.get(routeKey, 0)
        if self._config:
            self._config.preview_fps_cap = cap
        logger.info(f"[Capture][Preview] FPS cap set to {cap or 'uncapped'}.")
        win = self.window()
        if hasattr(win, 'previewPanel'):
            win.previewPanel.applyFpsCap()

    def _onNdiBandwidthChanged(self, text):
        if self._config:
            self._config.ndi_bandwidth = str(text).lower()

    def _onNdiSourceChanged(self, text):
        if not self._config or self._isLoadingConfig:
            return
        source_name = self.ndiSourceCombo.currentData()
        if not isinstance(source_name, str) or not source_name.strip():
            return
        source_name = source_name.strip()
        if not source_name:
            return
        old_name = str(getattr(self._config, 'ndi_source_name', '')).strip()
        self._config.ndi_source_name = source_name
        if source_name != old_name:
            self._config.ndi_force_reconnect = True
            logger.info(f"[Capture][NDI] Source changed to '{source_name}' — reconnecting...")

    def _queryUvcHwInfo(self):
        """Read the live UVC device's actual resolution/FPS.

        Reads config.uvc_actual_* (published by UVCCapture.__init__ from its
        own already-open handle) instead of opening a second competing
        cv2.VideoCapture to the same device index — most UVC/webcam drivers
        don't handle two simultaneous open handles gracefully, and a second
        handle opened while the AI loop's live capture is actively streaming
        can stall/corrupt frames on that live handle (this was the root
        cause of erratic aim while adjusting UVC settings).
        """
        if not self._config:
            self.uvcHwInfoLabel.setText("—")
            return
        w = int(getattr(self._config, 'uvc_actual_width', 0) or 0)
        h = int(getattr(self._config, 'uvc_actual_height', 0) or 0)
        fps = float(getattr(self._config, 'uvc_actual_fps', 0.0) or 0.0)
        if w <= 0 or h <= 0:
            self.uvcHwInfoLabel.setText("—  (device not available)")
            return
        fps_str = f"{fps:.1f}" if fps > 0 else "?"

        # uvc_actual_width/height is always the raw negotiated capture
        # resolution — in Fixed crop mode the AI pipeline actually only
        # ever sees a smaller, centered square of it (see UVCCapture's
        # _fixed_region / get_capture_dimensions()). The preview keeps
        # showing the full frame too, so without this there was no visible
        # confirmation anywhere that Fixed mode was doing anything.
        crop_mode = str(getattr(self._config, 'uvc_crop_mode', 'dynamic')).lower()
        if crop_mode == 'fixed':
            crop_size = int(getattr(self._config, 'detect_range_size', 0) or 0) & ~1
            crop_size = max(0, min(crop_size, w, h))
            if crop_size > 0:
                self.uvcHwInfoLabel.setText(
                    f"{w} × {h} @ {fps_str} fps  →  {crop_size} × {crop_size} (fixed crop)"
                )
                return

        self.uvcHwInfoLabel.setText(f"{w} × {h} @ {fps_str} fps")

    def _refreshNdiHwInfo(self):
        """Read NDI stream resolution/FPS from config fields written by NDICapture."""
        if not self._config:
            self.ndiHwInfoLabel.setText("—")
            return
        w = int(getattr(self._config, 'ndi_width', 0) or 0)
        h = int(getattr(self._config, 'ndi_height', 0) or 0)
        fps = float(getattr(self._config, 'source_nominal_fps', 0.0) or 0.0)
        if w > 0 and h > 0:
            fps_str = f"{fps:.1f}" if fps > 0 else "?"
            self.ndiHwInfoLabel.setText(f"{w} × {h} @ {fps_str} fps")
        else:
            self.ndiHwInfoLabel.setText("—  (connect source to see info)")

    def _onUdpBindIpChanged(self, text):
        if self._isLoadingConfig or not self._config:
            return
        self._config.udp_bind_ip = str(text)

    def _onUdpPortChanged(self, value):
        if self._isLoadingConfig or not self._config:
            return
        self._config.udp_bind_port = int(value)

    def _onUdpRefreshClicked(self):
        if self._config:
            self._config.udp_force_restart = True
            logger.info('[Capture][UDP] Restart requested — receiver will reinitialize within ~0.5s.')

    def _onHudUdpEnabledChanged(self, checked):
        if self._config:
            self._config.hud_udp_enabled = bool(checked)
            self._updateWeaponDetectVisibility()

    def _onHudUdpPortChanged(self, value):
        if self._isLoadingConfig or not self._config:
            return
        self._config.hud_udp_bind_port = int(value)

    def _onOcrUdpEnabledChanged(self, checked):
        if self._config:
            self._config.ocr_udp_enabled = bool(checked)
            self._updateWeaponDetectVisibility()

    def _onOcrUdpPortChanged(self, value):
        if self._isLoadingConfig or not self._config:
            return
        self._config.ocr_udp_bind_port = int(value)

    def _onOcrFpsChanged(self, value: int):
        if self._isLoadingConfig or not self._config:
            return
        self._config.second_inference_fps = max(1, min(10, value))

    def _onOcrScanClicked(self):
        self.ocrResultLabel.setText("Scanning...")
        self._scan_started = time.monotonic()
        mode = getattr(self._config, 'second_inference_mode', 'off') if self._config else 'off'
        if mode == 'v1_ocr':
            from core.ocr_inference import trigger_scan
            trigger_scan()
        elif mode == 'v2_onnx':
            from core.hud_inference import trigger_hud_scan
            trigger_hud_scan()
        QTimer.singleShot(1500, self._updateRoiPreview)

    def _updateRoiPreview(self):
        """The ROI preview lives in the right-hand preview panel now."""
        win = self.window()
        panel = getattr(win, 'previewPanel', None)
        if panel is not None and hasattr(panel, 'refreshRoiOnce'):
            panel.refreshRoiOnce()

    def _refreshOcrDisplay(self):
        mode = getattr(self._config, 'second_inference_mode', 'off') if self._config else 'off'

        if mode == 'v2_onnx':
            # Categorized status (weapon/fire-mode/attachments) replaces the
            # plain "Detected" line entirely for this mode — hud_categories
            # can only make sense of the YOLO detector's own class names, not
            # OCR's raw text.
            self.ocrResultCard.setVisible(False)
            self._setGroupVisible(self.weaponStatusWidget, True)
            from core.hud_inference import get_hud_results
            lines = get_hud_results()
            self.weaponStatusWidget.setStatus(parse_hud_status(lines))
            return

        self._setGroupVisible(self.weaponStatusWidget, False)
        self.smartDetectedCard.setVisible(mode == 'v1_ocr')
        if mode != 'v1_ocr':
            return                                  # off: the whole group is hidden by _updateWeaponDetectVisibility()
        self.ocrResultCard.setVisible(True)
        from core.weapon_state import format_smart_detected
        self.smartDetectedLabel.setText(format_smart_detected(
            getattr(self._config, 'weapon_state', None),
            t("smart_weapon", "Weapon"), t("smart_optic", "Optic"), t("smart_carried", "Carried"),
            attachments_label=t("smart_attachments", "Attachments")))
        self._fitValueLabel(self.smartDetectedLabel, self.smartDetectedCard)
        from core.ocr_inference import get_ocr_results
        lines = get_ocr_results()
        if lines:
            self.ocrResultLabel.setText("\n".join(lines))
            self._fitValueLabel(self.ocrResultLabel, self.ocrResultCard)
        elif self.ocrResultLabel.text() == "Scanning...":
            elapsed = time.monotonic() - getattr(self, '_scan_started', 0)
            if elapsed > 5:
                self.ocrResultLabel.setText("No result — check console for errors")
        else:
            self.ocrResultLabel.setText("—")

    @staticmethod
    def _fitValueLabel(label, card) -> None:
        """Grow the card to the label's line count: the glass row sizes itself from its title and
        description only, so a multi-line value would otherwise be clipped (second weapon hidden)."""
        lines = max(1, label.text().count("\n") + 1)
        need = lines * label.fontMetrics().lineSpacing() + 24
        if card.minimumHeight() != need:
            card.setMinimumHeight(max(need, 56))

    # ──────────────────────────────────────────────
    # Retranslate
    # ──────────────────────────────────────────────

    def retranslateUi(self):
        super().retranslateUi()
        self.dataView.retranslate()
        self.viewSegment.setItemText('capture', t("dc_tab_capture", "Capture"))
        self.viewSegment.setItemText('data', t("dc_tab_data", "Data Collection"))
        self.captureGroup.titleLabel.setText(t("capture_method_group", "Capture"))
        self.screenshotMethodCard.titleLabel.setText(t("screenshot_method"))
        self.screenshotIntervalCard.titleLabel.setText(t("capture_fps_limit", "Capture FPS Limit"))
        self.screenshotIntervalCard.contentLabel.setText(t(
            "capture_fps_limit_desc",
            "Maximum captures per second. For UDP/UVC, set this to your stream's FPS."))
        self.uvcGroup.titleLabel.setText("UVC Camera")
        self.uvcCaptureMethodCard.titleLabel.setText("UVC Capture Method")
        self.uvcCaptureMethodCard.contentLabel.setText(
            "msmf recommended for 1080p60 on Windows 10/11. If negotiation "
            "fails despite the device working fine in other DirectShow apps "
            "(e.g. OBS), try 'dshow' — it unlocks the DirectShow Engine "
            "option below. 'any' lets OpenCV auto-pick a backend."
        )
        self.uvcEngineCard.titleLabel.setText("DirectShow Engine")
        self.uvcEngineCard.contentLabel.setText(_UVC_ENGINE_DESC)
        self.uvcDeviceCard.titleLabel.setText("Device")
        self.uvcDeviceCard.contentLabel.setText("Select the UVC capture device")
        self.uvcResolutionCard.titleLabel.setText("Resolution")
        self.uvcResolutionCard.contentLabel.setText("Auto-detect supported resolutions")
        self.uvcFpsCard.titleLabel.setText("FPS")  # type: ignore[attr-defined]
        self.uvcVideoFormatCard.titleLabel.setText("Video Format")
        self.uvcVideoFormatCard.contentLabel.setText(
            "MJPEG (compressed) recommended for 1080p60+; YUY2/NV12/YUV420P "
            "are raw and need much more USB bandwidth at the same "
            "resolution/FPS."
        )
        self.uvcFfmpegPathCard.titleLabel.setText("FFmpeg Path")
        self.uvcFfmpegPathCard.contentLabel.setText(
            "Optional override — path to ffmpeg.exe. Leave blank to "
            "auto-detect (ffmpeg/ffmpeg.exe next to Axiom, then system PATH). "
            "Get an LGPL build from ffmpeg.org's build list if needed."
        )
        self.uvcCropModeCard.titleLabel.setText("Crop Mode")
        self.uvcCropModeCard.contentLabel.setText(
            "Dynamic: Axiom crops per-frame to the live Detection Range. "
            "Fixed: the crop rectangle is frozen (centered) at capture-start "
            "instead — a Detection Range change then needs a capture restart "
            "to take effect. With the FFmpeg toggle on, the crop also "
            "happens inside ffmpeg itself before the frame is piped back, "
            "so far less data crosses the subprocess pipe; otherwise this "
            "only freezes which region is used, no throughput difference."
        )
        self.uvcHwInfoCard.titleLabel.setText("Device Resolution & FPS")
        self.uvcHwInfoCard.contentLabel.setText("Actual values reported by the driver")
        self.uvcQueryBtn.setText("Query")
        self.uvcRefreshResolutionCard.titleLabel.setText("Refresh Device")
        self.uvcRefreshResolutionCard.contentLabel.setText(
            "Re-scan connected UVC devices and their supported resolutions/FPS"
        )
        self.uvcRefreshResolutionBtn.setText("Refresh Device")
        self.ndiGroup.titleLabel.setText("NDI")
        self.ndiSourceCard.titleLabel.setText("NDI Stream")
        self.ndiSourceCard.contentLabel.setText("Select the NDI source to capture")
        self.ndiRefreshCard.titleLabel.setText("Refresh NDI Streams")
        self.ndiRefreshBtn.setText(t("refresh"))
        self.ndiBandwidthCard.titleLabel.setText("NDI Bandwidth")
        self.ndiBandwidthCard.contentLabel.setText("Receive bandwidth for the NDI stream")
        self.ndiHwInfoCard.titleLabel.setText("Stream Resolution & FPS")
        self.ndiHwInfoCard.contentLabel.setText("Actual values from the active NDI source")
        self.ndiRefreshInfoBtn.setText("Refresh Info")
        self.udpGroup.titleLabel.setText("UDP Stream")
        self.udpSystemIpCard.titleLabel.setText("System IP Address")
        self.udpSystemIpCard.contentLabel.setText(
            f"Stream to: {', '.join(self._localIps) if self._localIps else '—'}"
        )
        self.udpBindIpCard.titleLabel.setText("Bind IP")
        self.udpBindIpCard.contentLabel.setText("Listen on a specific interface, or 0.0.0.0 for all")
        self.udpPortCard.titleLabel.setText("UDP Port")
        self.udpRefreshCard.titleLabel.setText("Restart Receiver")
        self.udpRefreshCard.contentLabel.setText("Stop and re-bind the UDP socket")
        self.hudUdpEnabledCard.titleLabel.setText("HUD UDP Stream")
        self.hudUdpEnabledCard.contentLabel.setText(
            "Read the HUD strip from its own UDP stream/port instead of the "
            "main capture frame above — needed when the main UDP stream is "
            "itself a centre crop that excludes the HUD"
        )
        self.hudUdpPortCard.titleLabel.setText("HUD UDP Port")
        self.ocrUdpEnabledCard.titleLabel.setText("OCR UDP Stream")
        self.ocrUdpEnabledCard.contentLabel.setText(
            "Read the weapon text for OCR from its own UDP stream/port "
            "(OBS \"UDP Stream (Weapon HUD)\" filter) instead of cropping the capture frame"
        )
        self.ocrUdpPortCard.titleLabel.setText("OCR UDP Port")
        self.udpRefreshBtn.setText(t("refresh"))
        self.previewGroup.titleLabel.setText(t("preview_group", "Preview"))
        self.uvcPreviewCard.titleLabel.setText("Capture Preview Stream")
        self._updateWeaponDetectVisibility()
        self.previewCropCard.titleLabel.setText(t("preview_crop_label"))
        self.previewCropCard.contentLabel.setText(t("preview_crop_desc"))
        self.uvcAlwaysOnTopCard.titleLabel.setText("Always On Top")
        self.previewFpsCapCard.titleLabel.setText("Preview FPS Cap")
        self.ocrGroup.titleLabel.setText(t("ocr_inferred_text", "Active Weapon"))
        self.ocrFpsCard.titleLabel.setText("OCR Capture FPS")
        self.ocrScanCard.titleLabel.setText("Scan ROI")
        self.ocrScanCard.contentLabel.setText("Run OCR on the fixed region once and update the ROI preview")
        self.ocrScanBtn.setText("Scan ROI")
        self.ocrResultCard.titleLabel.setText(t("ocr_result_title", "Detected"))
        self.smartDetectedCard.titleLabel.setText(t("smart_detected_title", "Held Weapon"))
        self.smartDetectedCard.contentLabel.setText(
            t("smart_detected_desc", "Held weapon and optic, matched against your weapon profiles"))
