"""Data Collection view of the Capture page (``core/data_collection.py``).

Two setting groups (controls + status) that ``CapturePage`` shows when its "Data Collection" tab is selected. Every
control writes straight to the live ``Config``; the page's 1 s tick calls ``load()`` to reflect changes. The master
Enable switch is runtime only on purpose (never persisted), so a recording can never start by itself.
"""
import os

from PyQt6.QtCore import Qt
from qfluentwidgets import ComboBox, FluentIcon, LineEdit, PushButton

from ..components.notify import notify
from ..components.slider_spin_card import SliderDoubleSpinCard, SliderSpinCard
from ..components.ui_kit import SettingCard, SettingCardGroup, SwitchSettingCard
from ..language_manager import t

# attr -> (i18n key, title, description). Re-translated from this table in retranslate().
_TEXT = {
    "enableCard": ("dc_enable", "Collect Images",
                   "Save a copy of the raw captured frame while this is on. Always off after a restart."),
    "nameCard": ("dc_name", "Name", "Prefix of every file name (letters, digits, - and _). Empty = a random name per run."),
    "intervalCard": ("dc_interval", "Capture Interval", "Minimum time between two saved images (ms)"),
    "delayCard": ("dc_delay", "Start Delay", "Wait this long (s) after the aim key engages before the first image"),
    "skipCard": ("dc_skip", "Skip Unchanged Frames",
                 "Do not save an image that looks the same as the last saved one"),
    "changeCard": ("dc_change", "Change Threshold", "How different a frame must be to count as changed (%)"),
    "confCard": ("dc_conf", "Minimum Confidence",
                 "Only save while the best detection reaches this confidence (%). 0 = off (also saves frames with "
                 "no detection)"),
    "aimingCard": ("dc_aiming", "Only While Aiming",
                   "Off also saves while only detecting (needs Keep Detecting / idle detection to be on)"),
    "formatCard": ("dc_format", "Image Format", "PNG is lossless but large and slower. JPG is small and fast."),
    "qualityCard": ("dc_quality", "JPG Quality", "Higher = larger files, fewer artefacts"),
    "maxCard": ("dc_max", "Maximum Images", "Stop after this many images in one run. 0 = no limit"),
    "freeCard": ("dc_free", "Minimum Free Disk Space", "Stop when the drive has less than this (GB) free. 0 = off"),
    "statusCard": ("dc_status", "Status", "Off. Nothing is being saved."),
    "folderCard": ("dc_folder", "Open Folder", "user/data_collection/<dd-mm-yy>/<name>_<HH-MM-SS>.png"),
}


class DataCollectionView:
    """Owns the groups; the page adds ``group`` and ``statusGroup`` to its layout and calls ``load()``/``retranslate()``."""

    def __init__(self, parent, page):
        self._page = page
        self._config = None
        self._loading = False
        self._lastStopShown = ""
        self.group = SettingCardGroup(t("dc_group", "Data Collection"), parent)
        self.statusGroup = SettingCardGroup(t("dc_status_group", "Collected Images"), parent)

        self.enableCard = SwitchSettingCard(FluentIcon.CAMERA, "", "", parent=self.group)
        self.nameEdit = LineEdit()
        self.nameEdit.setPlaceholderText(t("dc_name_placeholder", "random"))
        self.nameEdit.setMinimumWidth(180)
        self.nameEdit.setMaxLength(40)
        self.nameCard = SettingCard(FluentIcon.EDIT, "", "", self.group)
        self.nameCard.hBoxLayout.addWidget(self.nameEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.nameCard.hBoxLayout.addSpacing(16)
        self.intervalCard = SliderSpinCard(FluentIcon.STOP_WATCH, "", 100, 60000, suffix=" ms", parent=self.group)
        self.delayCard = SliderDoubleSpinCard(FluentIcon.HISTORY, "", 0.0, 60.0, decimals=1, step=0.5,
                                              suffix=" s", parent=self.group)
        self.skipCard = SwitchSettingCard(FluentIcon.FILTER, "", "", parent=self.group)
        self.changeCard = SliderDoubleSpinCard(FluentIcon.SETTING, "", 0.1, 50.0, decimals=1, step=0.1,
                                               suffix=" %", parent=self.group)
        self.confCard = SliderSpinCard(FluentIcon.ACCEPT, "", 0, 100, suffix=" %", parent=self.group)
        self.aimingCard = SwitchSettingCard(FluentIcon.VIEW, "", "", parent=self.group)
        self.formatCombo = ComboBox()
        self.formatCombo.addItems(["PNG", "JPG"])
        self.formatCombo.setMinimumWidth(100)
        self.formatCard = SettingCard(FluentIcon.PHOTO, "", "", self.group)
        self.formatCard.hBoxLayout.addWidget(self.formatCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.formatCard.hBoxLayout.addSpacing(16)
        self.qualityCard = SliderSpinCard(FluentIcon.IMAGE_EXPORT, "", 60, 100, suffix="", parent=self.group)
        self.maxCard = SliderSpinCard(FluentIcon.SAVE, "", 0, 100000, suffix="", parent=self.group)
        self.freeCard = SliderDoubleSpinCard(FluentIcon.INFO, "", 0.0, 500.0, decimals=1, step=0.5,
                                             suffix=" GB", parent=self.group)

        self.statusCard = SettingCard(FluentIcon.INFO, "", "", self.statusGroup)
        self.openBtn = PushButton(FluentIcon.FOLDER, t("dc_open", "Open"))
        self.folderCard = SettingCard(FluentIcon.FOLDER, "", "", self.statusGroup)
        self.folderCard.hBoxLayout.addWidget(self.openBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.folderCard.hBoxLayout.addSpacing(16)

        for card in (self.enableCard, self.nameCard, self.intervalCard, self.delayCard, self.skipCard,
                     self.changeCard, self.confCard, self.aimingCard, self.formatCard, self.qualityCard,
                     self.maxCard, self.freeCard):
            self.group.addSettingCard(card)
        self.statusGroup.addSettingCard(self.statusCard)
        self.statusGroup.addSettingCard(self.folderCard)

        self.retranslate()
        self._connect()
        self.advancedCards = ("changeCard", "qualityCard", "maxCard", "freeCard")

    # ── wiring ─────────────────────────────────────────────────────────────────────────────────
    def _connect(self):
        self.enableCard.checkedChanged.connect(lambda v: self._set("data_collection_enabled", bool(v)))
        self.nameEdit.editingFinished.connect(self._onNameChanged)
        self.intervalCard.valueChanged.connect(lambda v: self._set("data_collection_interval_ms", int(v)))
        self.delayCard.valueChanged.connect(lambda v: self._set("data_collection_start_delay_s", float(v)))
        self.skipCard.checkedChanged.connect(self._onSkipChanged)
        self.changeCard.valueChanged.connect(lambda v: self._set("data_collection_change_pct", float(v)))
        self.confCard.valueChanged.connect(lambda v: self._set("data_collection_min_confidence", int(v)))
        self.aimingCard.checkedChanged.connect(lambda v: self._set("data_collection_only_while_aiming", bool(v)))
        self.formatCombo.currentIndexChanged.connect(self._onFormatChanged)
        self.qualityCard.valueChanged.connect(lambda v: self._set("data_collection_jpg_quality", int(v)))
        self.maxCard.valueChanged.connect(lambda v: self._set("data_collection_max_images", int(v)))
        self.freeCard.valueChanged.connect(lambda v: self._set("data_collection_min_free_gb", float(v)))
        self.openBtn.clicked.connect(self._onOpenFolder)

    def _set(self, name, value):
        if self._loading or self._config is None:
            return
        setattr(self._config, name, value)

    def _onNameChanged(self):
        from core.data_collection import sanitize_name
        clean = sanitize_name(self.nameEdit.text())
        if clean != self.nameEdit.text():
            self.nameEdit.setText(clean)
        self._set("data_collection_name", clean)

    def _onSkipChanged(self, checked):
        self._set("data_collection_skip_unchanged", bool(checked))
        self.changeCard.setVisible(bool(checked))

    def _onFormatChanged(self, _index):
        fmt = "jpg" if self.formatCombo.currentIndex() == 1 else "png"
        self._set("data_collection_format", fmt)
        self.qualityCard.setVisible(fmt == "jpg")

    def _onOpenFolder(self):
        from core.data_collection import base_dir
        folder = getattr(self._config, "data_collection_folder", "") or base_dir()
        try:
            os.makedirs(folder, exist_ok=True)
            os.startfile(folder)                       # Windows; the host machine, not a remote browser
        except (AttributeError, OSError) as exc:
            notify(self._page, "warning", t("dc_open_failed", "Could not open the folder"), str(exc))

    # ── config <-> widgets ─────────────────────────────────────────────────────────────────────
    def load(self, config):
        """Copy the live Config into the widgets (called by the page's full load and its 1 s refresh)."""
        self._config = config
        if config is None:
            return
        self._loading = True
        try:
            g = lambda n, d: getattr(config, n, d)      # noqa: E731
            self.enableCard.setChecked(bool(g("data_collection_enabled", False)))
            if not self.nameEdit.hasFocus() and self.nameEdit.text() != g("data_collection_name", ""):
                self.nameEdit.setText(str(g("data_collection_name", "")))
            self.intervalCard.setValue(int(g("data_collection_interval_ms", 1000)))
            self.delayCard.setValue(float(g("data_collection_start_delay_s", 0.0)))
            skip = bool(g("data_collection_skip_unchanged", True))
            self.skipCard.setChecked(skip)
            self.changeCard.setValue(float(g("data_collection_change_pct", 2.0)))
            self.changeCard.setVisible(skip)
            self.confCard.setValue(int(g("data_collection_min_confidence", 0)))
            self.aimingCard.setChecked(bool(g("data_collection_only_while_aiming", True)))
            jpg = str(g("data_collection_format", "png")).lower() == "jpg"
            if self.formatCombo.currentIndex() != (1 if jpg else 0):
                self.formatCombo.setCurrentIndex(1 if jpg else 0)
            self.qualityCard.setValue(int(g("data_collection_jpg_quality", 90)))
            self.qualityCard.setVisible(jpg)
            self.maxCard.setValue(int(g("data_collection_max_images", 5000)))
            self.freeCard.setValue(float(g("data_collection_min_free_gb", 2.0)))
            status = str(g("data_collection_status", "") or "")
            self.statusCard.contentLabel.setText(status or t("dc_status_desc", "Off. Nothing is being saved."))
            if (status.startswith("Stopped") and not g("data_collection_enabled", False)
                    and status != self._lastStopShown):
                self._lastStopShown = status
                notify(self._page, "warning", t("dc_stopped", "Data collection stopped"), status)
            elif not status.startswith("Stopped"):
                self._lastStopShown = ""
        finally:
            self._loading = False

    def retranslate(self):
        for attr, (key, title, desc) in _TEXT.items():
            card = getattr(self, attr)
            card.titleLabel.setText(t(key, title))
            card.contentLabel.setText(t(key + "_desc", desc) if desc else "")
        if self._config is not None:                  # the status line is live text: put it back after the generic one
            self.load(self._config)
        self.group.titleLabel.setText(t("dc_group", "Data Collection"))
        self.statusGroup.titleLabel.setText(t("dc_status_group", "Collected Images"))
        self.openBtn.setText(t("dc_open", "Open"))
        self.nameEdit.setPlaceholderText(t("dc_name_placeholder", "random"))
