# model_page.py
"""Model Page — model selection, inference backend, and model inspector."""

import json
import logging
import os
import subprocess
import time
from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QTextEdit, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    FluentIcon,
    ComboBox, PushButton, InfoBar, InfoBarPosition, SearchLineEdit, ProgressBar, ScrollArea, qconfig,
)
from ..components.ui_kit import Card, TextStyler, SettingCard, SettingCardGroup

from core.paths import hud_model_dir, list_onnx, model_dir as _model_dir_path, project_root, trt_installer_path
from ..base_page import BasePage
from ..components.notify import notify
from ..language_manager import t
from ..theme_colors import ThemeColors

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# model notes helpers (user/model_notes.json, formerly model_info.json)
# ──────────────────────────────────────────────

def _notes_path() -> str:
    from core.paths import user_path
    return user_path("model_notes.json")


def _load_notes() -> dict:
    p = _notes_path()
    if os.path.exists(p):
        try:
            with open(p, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_notes(data: dict) -> None:
    with open(_notes_path(), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _default_template(model_name: str) -> str:
    return (
        f"### Recommend settings for {model_name}\n"
        "**Game Settings**\n"
        "Enter settings here\n\n"
        "**AI Settings**\n"
        "Enter settings here"
    )


# ──────────────────────────────────────────────
# Model notes card widget
# ──────────────────────────────────────────────

class _ModelNotesCard(Card):
    """Per-model notes card with view/edit mode, saved to user/model_notes.json."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_model = ""
        self._notes_data: dict = {}
        self._raw_text = ""

        self._titleLabel = QLabel("Model Notes")
        TextStyler(self._titleLabel, "font-size:14px;font-weight:700;")

        self._editBtn = PushButton("Edit")
        self._editBtn.setFixedWidth(80)
        self._editBtn.clicked.connect(self._onEditSaveClicked)

        headerRow = QHBoxLayout()
        headerRow.addWidget(self._titleLabel)
        headerRow.addStretch(1)
        headerRow.addWidget(self._editBtn)

        self._textEdit = QTextEdit()
        self._textEdit.setReadOnly(True)
        self._textEdit.setFixedHeight(160)
        self._textEdit.setAcceptRichText(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)
        layout.addLayout(headerRow)
        layout.addWidget(self._textEdit)

    def setModel(self, model_name: str) -> None:
        self._current_model = model_name
        self._notes_data = _load_notes()
        text = self._notes_data.get(model_name) if model_name else ""
        if not text:
            text = _default_template(model_name) if model_name else ""
        self._raw_text = text
        self._editBtn.setText("Edit")
        self._showRendered()

    def _showRendered(self) -> None:
        """View mode: render the raw markdown source as formatted text."""
        self._textEdit.setReadOnly(True)
        self._textEdit.setMarkdown(self._raw_text)

    def _showEditable(self) -> None:
        """Edit mode: show the raw markdown source for editing."""
        self._textEdit.setReadOnly(False)
        self._textEdit.setPlainText(self._raw_text)
        self._textEdit.setFocus()

    def _onEditSaveClicked(self) -> None:
        if self._textEdit.isReadOnly():
            self._editBtn.setText("Save")
            self._showEditable()
        else:
            self._raw_text = self._textEdit.toPlainText()
            if self._current_model:
                self._notes_data[self._current_model] = self._raw_text
                _save_notes(self._notes_data)
            self._editBtn.setText("Edit")
            self._showRendered()


class _ModelInspectWorker(QThread):
    """Background worker that inspects a model file and emits the result as a string."""

    resultReady = pyqtSignal(str)

    def __init__(self, inspect_path: str, runtime: dict | None = None, parent=None):
        super().__init__(parent)
        self._inspect_path = inspect_path
        self._runtime = runtime

    def run(self) -> None:
        try:
            from model_detect import inspect_model
            info = inspect_model(self._inspect_path)
            if self._runtime is not None:
                # File facts + a clear "precision in use / selected / pending" block taken
                # from the live session -- not the filename-derived precision.
                from core.model_runtime import compose_info_text
                text = compose_info_text(info, self._runtime)
            else:
                parts = []
                if info.get("format"):
                    parts.append(info["format"])
                parts.append(f"Input: {info['input_size']}")
                if info.get("num_classes"):
                    parts.append(f"Classes: {info['num_classes']}")
                if info.get("file_size"):
                    parts.append(info["file_size"])
                text = "  •  ".join(parts)
        except Exception as exc:
            # The card shows only the first 120 characters; the full traceback is what diagnoses a broken model.
            logger.warning("[Model] inspecting %s failed: %s", self._inspect_path, exc, exc_info=True)
            text = str(exc)[:120]
        self.resultReady.emit(text)


# ──────────────────────────────────────────────
# Model library (the catalogue of downloadable models, core/model_catalog.py)
# ──────────────────────────────────────────────

def _fmt_size(num_bytes) -> str:
    try:
        return f"{float(num_bytes) / (1024 * 1024):.1f} MB"
    except (TypeError, ValueError):
        return ""


def _format(template: str, **values) -> str:
    """str.format that survives a translation which dropped or renamed a placeholder."""
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError):
        return template


class _ColoredText(QObject):
    """Keeps a label's colour in step with the light/dark theme from one ThemeColors pair (like
    TextStyler, but for a status colour instead of the plain text colour)."""

    def __init__(self, label: QLabel, pair, extra: str = ""):
        super().__init__(label)
        self._label, self._pair, self._extra = label, pair, extra
        qconfig.themeChanged.connect(self.apply)
        self.apply()

    def apply(self, *_args) -> None:
        self._label.setStyleSheet(f"color:{self._pair.get()};background:transparent;border:none;{self._extra}")


class _LibraryRow(QWidget):
    """One catalogue model: name, a line of facts, and its state — a Downloaded label, a Download
    button, or a progress bar with Cancel. Updated in place while a download runs."""

    downloadClicked = pyqtSignal(str)
    cancelClicked = pyqtSignal()

    def __init__(self, entry: dict, parent=None):
        super().__init__(parent)
        self.file = entry["file"]
        self._entry = entry

        self.nameLabel = QLabel(entry["file"])
        self.nameLabel.setToolTip(entry.get("description") or entry["file"])
        TextStyler(self.nameLabel, "font-size:13px;font-weight:600;")
        self.metaLabel = QLabel(self._metaText(entry))
        TextStyler(self.metaLabel, "font-size:12px;", muted=True)
        textColumn = QVBoxLayout()
        textColumn.setSpacing(2)
        textColumn.addWidget(self.nameLabel)
        textColumn.addWidget(self.metaLabel)

        self.downloadedLabel = QLabel()
        _ColoredText(self.downloadedLabel, ThemeColors.SUCCESS, "font-size:13px;font-weight:700;")
        self.noteLabel = QLabel()
        TextStyler(self.noteLabel, "font-size:12px;", muted=True)
        self.downloadBtn = PushButton()
        self.downloadBtn.setFixedWidth(110)
        self.progress = ProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setFixedWidth(150)
        self.progressLabel = QLabel()
        TextStyler(self.progressLabel, "font-size:12px;", muted=True)
        self.cancelBtn = PushButton()
        self.cancelBtn.setFixedWidth(90)

        self.downloadBtn.clicked.connect(lambda: self.downloadClicked.emit(self.file))
        self.cancelBtn.clicked.connect(self.cancelClicked.emit)

        right = QHBoxLayout()
        right.setSpacing(8)
        for widget in (self.downloadedLabel, self.noteLabel, self.downloadBtn,
                       self.progressLabel, self.progress, self.cancelBtn):
            right.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(12)
        layout.addLayout(textColumn, 1)
        layout.addLayout(right)
        self.apply(entry, {}, False)

    @staticmethod
    def _metaText(entry: dict) -> str:
        parts = []
        if entry.get("kind") == "hud":
            parts.append(t("model_library_hud", "HUD"))
        if entry.get("game"):
            parts.append(entry["game"])
        if entry.get("input"):
            parts.append(f"{entry['input']} px")
        if entry.get("precision"):
            parts.append(entry["precision"])
        parts.append(_fmt_size(entry.get("size")))
        return "  ·  ".join(p for p in parts if p)

    def apply(self, entry: dict, download: dict, other_download_running: bool) -> None:
        """Show the state for ``entry["status"]``: downloaded / available / differs / downloading."""
        self._entry = entry
        status = entry.get("status")
        compatible = entry.get("compatible", True)
        available = status == "available"
        downloading = status == "downloading"
        self.downloadedLabel.setText(t("model_library_downloaded", "Downloaded"))
        self.downloadedLabel.setVisible(status == "downloaded")
        if status == "differs":
            self.noteLabel.setText(t("model_library_differs", "A different file has this name"))
        else:
            self.noteLabel.setText(_format(t("model_library_needs_newer", "Needs Axiom {version}"),
                                           version=entry.get("min_app_version", "")))
        self.noteLabel.setVisible(status == "differs" or (available and not compatible))
        self.downloadBtn.setText(t("model_library_download", "Download"))
        self.downloadBtn.setVisible(available and compatible)
        self.downloadBtn.setEnabled(not other_download_running)
        self.cancelBtn.setText(t("model_library_cancel", "Cancel"))
        for widget in (self.progress, self.progressLabel, self.cancelBtn):
            widget.setVisible(downloading)
        if downloading:
            total = download.get("total") or entry.get("size") or 1
            done = download.get("bytes", 0)
            self.progress.setValue(max(0, min(100, int(done * 100 / total))))
            self.progressLabel.setText(f"{_fmt_size(done)} / {_fmt_size(total)}")


class _ModelLibraryCard(Card):
    """Lists every model in the catalogue with its local state: a Downloaded label when the file is
    already in Model/ (or Model_Hud/), otherwise a Download button. Pure view: the page fetches the
    snapshot (app_controller.get_model_catalog()) and calls setCatalog(); this card only emits
    requests."""

    downloadRequested = pyqtSignal(str)
    cancelRequested = pyqtSignal()
    refreshRequested = pyqtSignal()

    _MAX_LIST_HEIGHT = 340

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: dict = {}
        self._row_key = None
        self._snapshot: dict = {}

        self._titleLabel = QLabel(t("model_library", "Model Library"))
        TextStyler(self._titleLabel, "font-size:14px;font-weight:700;")
        self.refreshBtn = PushButton(t("model_library_refresh", "Refresh"))
        self.refreshBtn.setFixedWidth(90)
        self.refreshBtn.clicked.connect(self.refreshRequested.emit)
        headerRow = QHBoxLayout()
        headerRow.addWidget(self._titleLabel)
        headerRow.addStretch(1)
        headerRow.addWidget(self.refreshBtn)

        self.statusLabel = QLabel()
        self.statusLabel.setWordWrap(True)
        TextStyler(self.statusLabel, "font-size:12px;", muted=True)

        self._body = QWidget()
        self._rowsLayout = QVBoxLayout(self._body)
        self._rowsLayout.setContentsMargins(0, 0, 16, 0)       # the fluent scrollbar overlays the list
        self._rowsLayout.setSpacing(8)
        self._rowsLayout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll = ScrollArea()                 # fluent scrollbar, like the rest of the page
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(self._body)
        self.scroll.enableTransparentBackground()  # after setWidget: it also clears the body's background
        self.scroll.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)
        layout.addLayout(headerRow)
        layout.addWidget(self.statusLabel)
        layout.addWidget(self.scroll)
        self._updateStatusLine({})

    def retranslateUi(self) -> None:
        self._titleLabel.setText(t("model_library", "Model Library"))
        self.refreshBtn.setText(t("model_library_refresh", "Refresh"))
        self._row_key = None                      # rebuild the rows so their texts are translated again
        self.setCatalog(self._snapshot)

    def setCatalog(self, snapshot: dict) -> None:
        self._snapshot = snapshot or {}
        entries = self._snapshot.get("entries", [])
        download = self._snapshot.get("download", {})
        key = tuple((e.get("kind"), e.get("file")) for e in entries)
        if key != self._row_key:
            self._rebuild(entries)
            self._row_key = key
        busy = bool(download.get("running"))
        for entry in entries:
            row = self._rows.get((entry.get("kind"), entry.get("file")))
            if row is not None:
                row.apply(entry, download, busy)
        self._updateStatusLine(self._snapshot)
        self.refreshBtn.setEnabled(not self._snapshot.get("loading"))

    def _rebuild(self, entries: list) -> None:
        for row in self._rows.values():
            self._rowsLayout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._rows = {}
        for entry in entries:
            row = _LibraryRow(entry, self._body)
            row.downloadClicked.connect(self.downloadRequested.emit)
            row.cancelClicked.connect(self.cancelRequested.emit)
            self._rowsLayout.addWidget(row)
            self._rows[(entry.get("kind"), entry.get("file"))] = row
        self.scroll.setVisible(bool(entries))
        if entries:
            self._body.adjustSize()
            self.scroll.setFixedHeight(min(self._MAX_LIST_HEIGHT, self._body.sizeHint().height() + 4))

    def _updateStatusLine(self, snapshot: dict) -> None:
        entries = snapshot.get("entries", [])
        error = snapshot.get("error", "")
        fetched = snapshot.get("fetched_at") or 0
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(fetched)) if fetched else "—"
        if entries:
            text = _format(t("model_library_updated", "Updated {when}  ·  {count} models"),
                           when=when, count=len(entries))
            if snapshot.get("loading"):
                text += "  ·  " + t("model_library_refreshing", "Refreshing…")
            elif error:
                text = _format(t("model_library_offline",
                                 "Could not refresh ({error}). Showing the saved list from {when}."),
                               error=error, when=when)
        elif snapshot.get("loading"):
            text = t("model_library_loading", "Loading the catalogue…")
        elif error:
            text = _format(t("model_library_error", "Could not load the catalogue: {error}"), error=error)
        else:
            text = t("model_library_empty",
                     "No catalogue loaded yet. Click Refresh to fetch the list of models you can download.")
        self.statusLabel.setText(text)


class ModelPage(BasePage):
    """Model configuration page: model file, inference backend, and live model info."""

    def __init__(self, parent=None):
        super().__init__("tab_model", parent)
        self._config = None
        self._isLoadingConfig = False
        self._trt_installer_launched = False
        self._inspect_worker = None
        # Replaced workers still running: kept referenced until they finish,
        # because destroying a running QThread aborts the whole process.
        self._stale_inspect_workers = []
        self._all_model_files = []  # master list; modelSearchEdit filters a view of this
        self._model_engine_cached: dict = {}  # {model_basename: has_cached_.engine}, set by _refreshModelList()
        self._last_folder_scan = 0.0  # monotonic time of the last folder rescan
        self._last_inspected_key = None  # (inspect_path, mtime) of the last file actually inspected
        # Model Library: polled while a catalogue refresh or a download runs (never otherwise)
        self._libraryTimer = QTimer(self)
        self._libraryTimer.setInterval(250)
        self._libraryTimer.timeout.connect(self._onLibraryTick)
        self._library_seen_run = None     # download run_id whose result was already announced
        self._library_user_refresh = False
        self._initWidgets()
        self._initLayout()
        self._connectSignals()

    def setConfig(self, config):
        """Full load, including the Model/ and Model_Hud/ folder scans."""
        self._config = config
        self._loadFromConfig(devices=True)

    def refreshFromConfig(self):
        """Light re-sync for the 1 s window tick: select what Config says in
        the existing lists — no folder scans, no game.json read, and the
        notes card only reloads when the model actually changed."""
        self._loadFromConfig(devices=False)

    def showEvent(self, event):
        super().showEvent(event)
        # Pick up added/removed model files on page open, at most every 10 s.
        if self._config and time.monotonic() - self._last_folder_scan >= 10.0:
            self._loadFromConfig(devices=True)

    # ──────────────────────────────────────────────
    # Widget initialisation
    # ──────────────────────────────────────────────

    def _initWidgets(self):
        self.modelGroup = SettingCardGroup(t("model_settings"), self.scrollWidget)

        # Search box — a plain filter over modelCombo's item list rather than
        # an editable combo, so there's no risk of a stray Enter press adding
        # a phantom "model" that doesn't correspond to a real .onnx file.
        self.modelSearchEdit = SearchLineEdit()
        self.modelSearchEdit.setPlaceholderText(t("model_search_placeholder", "Search models…"))
        self.modelSearchEdit.setMinimumWidth(220)
        self.modelSearchCard = SettingCard(
            FluentIcon.SEARCH,
            t("model_search", "Search Models"),
            t("model_search_desc", "Filter the model list below by filename"),
            self.modelGroup
        )
        self.modelSearchCard.hBoxLayout.addWidget(self.modelSearchEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.modelSearchCard.hBoxLayout.addSpacing(16)

        self.modelCombo = ComboBox()
        self.modelCombo.setMinimumWidth(200)
        self.precisionCombo = ComboBox()
        self.precisionCombo.addItems(["FP32", "FP16"])
        self.precisionCombo.setMinimumWidth(100)
        self.modelCard = SettingCard(
            FluentIcon.ROBOT,
            t("model"),
            "",
            self.modelGroup
        )
        self.modelCard.hBoxLayout.addWidget(self.precisionCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.modelCard.hBoxLayout.addSpacing(8)
        self.modelCard.hBoxLayout.addWidget(self.modelCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.modelCard.hBoxLayout.addSpacing(16)

        # Live model info — displayed as the card subtitle (contentLabel)
        self.modelInfoCard = SettingCard(
            FluentIcon.INFO,
            t("model_info", "Model Info"),
            t("model_inspecting", "Inspecting…"),
            self.modelGroup,
        )
        self.modelInfoCard.contentLabel.setWordWrap(True)

        self.inferenceBackendCombo = ComboBox()
        self.inferenceBackendCombo.addItems(["Auto", "TensorRT", "DirectML", "CPU"])
        self.inferenceBackendCombo.setMinimumWidth(150)
        self.inferenceBackendCard = SettingCard(
            FluentIcon.COMMAND_PROMPT,
            t("inference_backend"),
            "",
            self.modelGroup
        )
        self.inferenceBackendCard.hBoxLayout.addWidget(self.inferenceBackendCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.inferenceBackendCard.hBoxLayout.addSpacing(16)

        self.openModelFolderBtn = PushButton(t("open_model_folder"))
        self.openModelFolderCard = SettingCard(
            FluentIcon.FOLDER,
            t("open_model_folder"),
            "",
            self.modelGroup
        )
        self.openModelFolderCard.hBoxLayout.addWidget(self.openModelFolderBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.openModelFolderCard.hBoxLayout.addSpacing(16)

        self.modelNotesCard = _ModelNotesCard(self.scrollWidget)
        self.libraryCard = _ModelLibraryCard(self.scrollWidget)

        # === Model HUD Settings ===
        self.hudModelGroup = SettingCardGroup("Model HUD Settings", self.scrollWidget)

        self.hudGameCombo = ComboBox()
        self.hudGameCombo.setMinimumWidth(200)
        self.hudGameCard = SettingCard(
            FluentIcon.GAME,
            "Game Profile",
            "HUD region coords loaded from game.json",
            self.hudModelGroup,
        )
        self.hudGameCard.hBoxLayout.addWidget(self.hudGameCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.hudGameCard.hBoxLayout.addSpacing(16)

        self.hudModelCombo = ComboBox()
        self.hudModelCombo.setMinimumWidth(200)
        self.hudModelCard = SettingCard(
            FluentIcon.ROBOT,
            "HUD Model",
            "YOLO11n .onnx model from Model_Hud/ for V2 weapon detection",
            self.hudModelGroup,
        )
        self.hudModelCard.hBoxLayout.addWidget(self.hudModelCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.hudModelCard.hBoxLayout.addSpacing(16)

    # ──────────────────────────────────────────────
    # Layout
    # ──────────────────────────────────────────────

    def _initLayout(self):
        self.modelGroup.addSettingCard(self.modelSearchCard)
        self.modelGroup.addSettingCard(self.modelCard)
        self.modelGroup.addSettingCard(self.modelInfoCard)
        self.modelGroup.addSettingCard(self.inferenceBackendCard)
        self.modelGroup.addSettingCard(self.openModelFolderCard)
        self.addContent(self.modelGroup)
        self.scrollLayout.addWidget(self.libraryCard)
        self.scrollLayout.addWidget(self.modelNotesCard)

        self.hudModelGroup.addSettingCard(self.hudGameCard)
        self.hudModelGroup.addSettingCard(self.hudModelCard)
        self.addContent(self.hudModelGroup)

        self.scrollLayout.addStretch(1)

    # ──────────────────────────────────────────────
    # Signal connections
    # ──────────────────────────────────────────────

    def _connectSignals(self):
        self.modelSearchEdit.textChanged.connect(self._onModelSearchChanged)
        self.modelCombo.currentTextChanged.connect(self._onModelChanged)
        self.precisionCombo.currentTextChanged.connect(self._onPrecisionChanged)
        self.inferenceBackendCombo.currentTextChanged.connect(self._onInferenceBackendChanged)
        self.openModelFolderBtn.clicked.connect(self._openModelFolder)
        self.hudGameCombo.currentTextChanged.connect(self._onHudGameChanged)
        self.hudModelCombo.currentTextChanged.connect(self._onHudModelChanged)
        self.libraryCard.downloadRequested.connect(self._onLibraryDownload)
        self.libraryCard.cancelRequested.connect(self._onLibraryCancel)
        self.libraryCard.refreshRequested.connect(self._onLibraryRefresh)

    # ──────────────────────────────────────────────
    # Config load
    # ──────────────────────────────────────────────

    def _loadFromConfig(self, devices: bool = True):
        """Copy Config into the widgets. devices=True also rescans the model
        folders and game.json (full load / page open); devices=False only
        selects entries in the lists already shown."""
        if not self._config:
            return
        self._isLoadingConfig = True
        if devices:
            self._last_folder_scan = time.monotonic()
        try:
            self.modelCombo.blockSignals(True)
            if devices:
                self._refreshModelList()
            model_name = os.path.basename(self._config.model_path or "")
            idx = -1
            for i in range(self.modelCombo.count()):
                if self.modelCombo.itemText(i).lower() == model_name.lower():
                    idx = i
                    break
            if idx >= 0:
                if idx != self.modelCombo.currentIndex():
                    self.modelCombo.setCurrentIndex(idx)
            elif model_name:
                # Keep a model that isn't in Model/ (or was removed) instead
                # of silently switching to another one: show it as an extra
                # entry that carries its real path.
                self.modelCombo.addItem(model_name, userData=self._config.model_path)
                self.modelCombo.setCurrentIndex(self.modelCombo.count() - 1)
            elif self.modelCombo.count() > 0:
                default_name = "ApexLegendsOrbeet_15k.onnx"
                default_idx = -1
                for i in range(self.modelCombo.count()):
                    if self.modelCombo.itemText(i).lower() == default_name.lower():
                        default_idx = i
                        break
                pick = default_idx if default_idx >= 0 else 0
                self.modelCombo.setCurrentIndex(pick)
                if self._config:
                    self._config.model_path = "Model/" + self.modelCombo.itemText(pick)
            self.modelCombo.blockSignals(False)

            self.precisionCombo.blockSignals(True)
            self.precisionCombo.setCurrentText(
                "FP16" if bool(getattr(self._config, "trt_fp16_enabled", False)) else "FP32")
            self.precisionCombo.blockSignals(False)

            backend_map = {
                "auto": "Auto",
                "tensorrt": "TensorRT",
                "cuda": "TensorRT",
                "directml": "DirectML",
                "cpu": "CPU",
            }
            self.inferenceBackendCombo.blockSignals(True)
            backend_text = backend_map.get(
                getattr(self._config, "inference_backend", "auto").lower(), "Auto"
            )
            self.inferenceBackendCombo.setCurrentText(backend_text)
            self.inferenceBackendCombo.blockSignals(False)
            self._updateInferenceBackendSubtitle()
        finally:
            self._isLoadingConfig = False

        # Load game profile combo (game.json)
        self.hudGameCombo.blockSignals(True)
        game_data = self._loadGameJson() if devices else None
        if game_data is not None:
            self.hudGameCombo.clear()
            for game_name in game_data:
                self.hudGameCombo.addItem(game_name)
        saved_game = getattr(self._config, 'hud_game', 'Apex Legends')
        game_idx = -1
        for i in range(self.hudGameCombo.count()):
            if self.hudGameCombo.itemText(i) == saved_game:
                game_idx = i
                break
        if game_idx >= 0:
            if game_idx != self.hudGameCombo.currentIndex():
                self.hudGameCombo.setCurrentIndex(game_idx)
        elif game_data is not None and self.hudGameCombo.count() > 0:
            self.hudGameCombo.setCurrentIndex(0)
            first_game = self.hudGameCombo.itemText(0)
            if self._config:
                self._config.hud_game = first_game
                self._config.hud_roi_coords = game_data.get(first_game, "")
        self.hudGameCombo.blockSignals(False)

        # Load HUD model combo
        self.hudModelCombo.blockSignals(True)
        if devices:
            self._refreshHudModelList()
        hud_path = getattr(self._config, 'hud_model_path', '') or ""
        hud_name = os.path.basename(hud_path)
        hud_idx = -1
        for i in range(self.hudModelCombo.count()):
            if self.hudModelCombo.itemText(i).lower() == hud_name.lower():
                hud_idx = i
                break
        if hud_idx >= 0:
            if hud_idx != self.hudModelCombo.currentIndex():
                self.hudModelCombo.setCurrentIndex(hud_idx)
        elif hud_name:
            # Same as the main model: keep a HUD model that isn't listed.
            self.hudModelCombo.addItem(hud_name, userData=hud_path)
            self.hudModelCombo.setCurrentIndex(self.hudModelCombo.count() - 1)
        elif self.hudModelCombo.count() > 0:
            self.hudModelCombo.setCurrentIndex(0)
            if self._config:
                self._config.hud_model_path = os.path.join("Model_Hud", self.hudModelCombo.itemText(0))
        self.hudModelCombo.blockSignals(False)

        self._updateHudGroupVisibility()
        self._applyModelBadges()            # also shows/hides the TensorRT-only precision combo

        # Kick off model inspection and load notes after config load
        self._updateModelInfo(self._config.model_path)
        # Reloading the notes card resets it (and drops an unsaved edit), so
        # only do it when the model actually changed.
        notes_model = os.path.basename(self._config.model_path or "")
        if notes_model != self.modelNotesCard._current_model:
            self.modelNotesCard.setModel(notes_model)
        if devices:
            self._refreshLibrary(auto_refresh=True)

    def _updateHudGroupVisibility(self):
        """The HUD model / game profile only matter to the ONNX weapon detector (Inference page ->
        Weapon Detection Method = v2_onnx); hidden otherwise, values kept."""
        mode = getattr(self._config, 'second_inference_mode', 'off') if self._config else 'off'
        self.hudModelGroup.setVisible(mode == 'v2_onnx')

    # ──────────────────────────────────────────────
    # Model inspector
    # ──────────────────────────────────────────────

    def _updateModelInfo(self, model_path: str) -> None:
        """Inspect the selected model in a QThread and update the info card via signal.

        Called from _loadFromConfig(), which itself runs on every setConfig()
        — including window.py's _onConfigSyncTick(), which re-calls
        setConfig() on this page once a second the whole time it's the
        visible page. Without the cache-key check below, that meant
        spawning a brand new inspection worker (and, for a cached TensorRT
        engine, constructing a fresh trt.Runtime — see model_detect.py's own
        comment on why that spammed the console) every single second even
        though nothing about the model had changed.
        """
        if not model_path:
            self._last_inspected_key = None
            self.modelInfoCard.contentLabel.setText(t("model_no_model", "No model selected."))
            return

        # Resolve paths on the main thread so the worker only gets an absolute path
        _root = project_root()
        full_onnx = model_path if os.path.isabs(model_path) else os.path.join(_root, model_path)

        # Prefer the cached TensorRT engine for the precision actually in use (the running
        # one when this model is loaded, else the selection) -- never "last in sort order".
        from core.model_runtime import describe_runtime, resolve_engine_path, runtime_signature
        runtime = describe_runtime(self._config, full_onnx) if self._config else None
        inspect_path = full_onnx
        if runtime is not None:
            engine = resolve_engine_path(self._config, full_onnx, runtime)
            if engine:
                inspect_path = engine

        # Skip re-inspecting a file we already have the answer for -- keyed on mtime too (a
        # fresh TensorRT build that overwrites the same .engine filename must be picked up)
        # and on the runtime state (switching FP32/FP16 or a model swap changes the text).
        try:
            inspect_mtime = os.path.getmtime(inspect_path)
        except OSError:
            inspect_mtime = None
        inspect_key = (inspect_path, inspect_mtime, runtime_signature(runtime) if runtime else None)
        if inspect_key == self._last_inspected_key:
            return
        self._last_inspected_key = inspect_key

        self.modelInfoCard.contentLabel.setText(t("model_inspecting", "Inspecting…"))

        # Retire any in-flight worker without blocking or dropping the last
        # reference to a running QThread (that aborts the process). Its result
        # is disconnected so it can't overwrite the new inspection's text.
        old = self._inspect_worker
        self._inspect_worker = None
        # Also prune any that finished without their signal reaching us.
        self._stale_inspect_workers = [w for w in self._stale_inspect_workers if w.isRunning()]
        if old is not None and old.isRunning():
            try:
                old.resultReady.disconnect()
            except TypeError:
                pass
            self._stale_inspect_workers.append(old)
            old.finished.connect(lambda w=old: self._dropStaleInspectWorker(w))

        worker = _ModelInspectWorker(inspect_path, runtime)
        worker.resultReady.connect(self.modelInfoCard.contentLabel.setText)
        worker.finished.connect(lambda w=worker: self._onInspectWorkerDone(w))
        self._inspect_worker = worker
        worker.start()

    def _onInspectWorkerDone(self, worker) -> None:
        """Clear the reference once *this* worker finishes — but only if it is
        still the current one, so a newer running worker is never dropped."""
        if self._inspect_worker is worker:
            self._inspect_worker = None

    def _dropStaleInspectWorker(self, worker) -> None:
        if worker in self._stale_inspect_workers:
            self._stale_inspect_workers.remove(worker)

    # ──────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────

    def _refreshModelList(self):
        """Rebuild the master model file list and show all of them
        (unfiltered) in modelCombo — callers that need to re-select the
        active/default model (_loadFromConfig()) do that immediately after
        this runs. _onModelSearchChanged() is the only thing that narrows
        the combo to a subset of self._all_model_files afterward."""
        self._all_model_files = list_onnx(_model_dir_path())
        self._model_engine_cached = self._computeEngineCacheStatus(self._all_model_files)
        self.modelCombo.clear()
        for name in self._all_model_files:
            self.modelCombo.addItem(name)
        self._applyModelBadges()
        self._updateModelCardLegend()

    def _computeEngineCacheStatus(self, names) -> dict:
        """{model_basename: already_has_a_cached_.engine}. Reuses
        session_utils.find_trt_engine_cache() exactly as-is — that function
        already only needs the model's basename (it matches against the
        stem in trt_cache/, an absolute path independent of Model/'s
        location), so no path resolution is needed here."""
        try:
            from core.session_utils import find_trt_engine_cache
        except Exception:
            return {}
        fp16 = bool(getattr(self._config, "trt_fp16_enabled", False)) if self._config else None
        return {name: find_trt_engine_cache(name, fp16=fp16) is not None for name in names}

    def _isTensorRtActive(self) -> bool:
        """True if TensorRT is what build_provider_list(config) would
        actually try first right now — the cached-engine badges are only
        meaningful under that condition, since picking any model under any
        other backend never attempts a TensorRT build either way."""
        if not self._config:
            return False
        try:
            from core.session_utils import effective_first_provider
            return effective_first_provider(self._config) == "TensorrtExecutionProvider"
        except Exception:
            return False

    def _applyModelBadges(self):
        """Icon each modelCombo entry ✓ (cached engine — loads instantly)
        or ⬇ (no cached engine yet — selecting it triggers the Convert tab's
        1-5 minute build, see _redirectToConvertIfNeeded()), before the user
        even opens the dropdown. Hidden entirely when TensorRT isn't the
        active backend, since cache status is irrelevant noise there."""
        trt_active = self._isTensorRtActive()
        # FP32/FP16 only selects which TensorRT engine is built/loaded; under any other backend it
        # does nothing, so it is hidden there (the saved choice is kept for when TensorRT is used).
        self.precisionCombo.setVisible(trt_active)
        for i in range(self.modelCombo.count()):
            if not trt_active:
                self.modelCombo.setItemIcon(i, None)
                continue
            cached = self._model_engine_cached.get(self.modelCombo.itemText(i), False)
            self.modelCombo.setItemIcon(i, FluentIcon.ACCEPT if cached else FluentIcon.CLOUD_DOWNLOAD)

    def _updateModelCardLegend(self):
        """Explain the badges (only shown while they're actually visible)
        as modelCard's subtitle — toggling the fixed height back and forth
        the way SettingCard's own constructor would for content="" vs. a
        real string."""
        if not self._all_model_files:
            # Empty state: say what to do instead of showing an empty drop-down.
            self.modelCard.contentLabel.setText(t(
                "model_empty_hint",
                "No .onnx models found. Put them in the Model folder (Open Model Folder below), then reopen this page."))
            self.modelCard.contentLabel.show()
            self.modelCard.setFixedHeight(70)
            return
        if self._isTensorRtActive():
            precision = "FP16" if bool(getattr(self._config, "trt_fp16_enabled", False)) else "FP32"
            self.modelCard.contentLabel.setText(t(
                "model_trt_badge_legend",
                "✓ = TensorRT engine already cached  ·  ⬇ = needs a one-time build (1-5 min)",
            ) + f"  ({precision})")
            self.modelCard.contentLabel.show()
            self.modelCard.setFixedHeight(70)
        else:
            self.modelCard.contentLabel.hide()
            self.modelCard.contentLabel.setText("")
            self.modelCard.setFixedHeight(50)

    def _onModelSearchChanged(self, query: str):
        """Live-filter modelCombo to entries matching `query` (case-
        insensitive substring) as the user types — but never hide the
        currently active model. Search only needs to help find something
        else to switch *to*; it must never make the combo appear to show
        the wrong "currently active" model just because the search text
        doesn't happen to match it."""
        if not self._all_model_files:
            return
        query = (query or '').strip().lower()
        current_name = os.path.basename(getattr(self._config, 'model_path', '') or '') if self._config else ''

        self.modelCombo.blockSignals(True)
        self.modelCombo.clear()
        matched_current = not current_name
        for name in self._all_model_files:
            if not query or query in name.lower():
                self.modelCombo.addItem(name)
                if name.lower() == current_name.lower():
                    matched_current = True
        if not matched_current and current_name:
            self.modelCombo.addItem(current_name, userData=self._config.model_path)
        idx = self.modelCombo.findText(current_name)
        if idx >= 0:
            self.modelCombo.setCurrentIndex(idx)
        self.modelCombo.blockSignals(False)
        self._applyModelBadges()

    def _refreshHudModelList(self):
        self.hudModelCombo.clear()
        for name in list_onnx(hud_model_dir()):
            self.hudModelCombo.addItem(name)

    def _loadGameJson(self) -> dict:
        """Read game.json from project root. Returns {} on missing/invalid file."""
        game_json_path = os.path.join(project_root(), "game.json")
        try:
            with open(game_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return {k: v for k, v in data.items() if isinstance(k, str)}
        except Exception:
            return {}

    def _openModelFolder(self):
        model_dir = _model_dir_path()
        if os.path.exists(model_dir):
            os.startfile(model_dir)

    def _updateInferenceBackendSubtitle(self):
        provider = getattr(self._config, "current_provider", "Unknown") if self._config else "Unknown"
        self.inferenceBackendCard.contentLabel.setText(
            f"{t('inference_backend_desc')} ({t('inference_backend_current')}: {provider})"
        )

    def _ensureTrtInstalled(self) -> None:
        self._trt_installer_launched = False
        try:
            import onnxruntime as _ort
            if "TensorrtExecutionProvider" in _ort.get_available_providers():
                return
        except Exception:
            pass
        localappdata = os.environ.get("LOCALAPPDATA", "")
        if localappdata:
            trt_libs = os.path.join(localappdata, "AxiomAI", "site-packages", "tensorrt_libs")
            if os.path.isdir(trt_libs):
                for name in os.listdir(trt_libs):
                    if name.lower().startswith("nvinfer") and name.lower().endswith(".dll"):
                        return
        bat_path = trt_installer_path()
        if not os.path.exists(bat_path):
            InfoBar.warning("TensorRT installer not found", f"Expected: {bat_path}",
                            duration=6000, isClosable=True, position=InfoBarPosition.TOP, parent=self)
            return
        subprocess.Popen([bat_path], shell=True)
        self._trt_installer_launched = True

    def _startRestartCountdown(self) -> None:
        # A second backend switch restarts the countdown instead of stacking another timer, and
        # closing the notice cancels the restart (the saved setting then applies on the next launch).
        if getattr(self, "_restarter", None) is None:
            from ..components.restart_countdown import RestartCountdown
            self._restarter = RestartCountdown(self, lambda: self._config)
        self._restarter.start()

    # ──────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────

    def _onPrecisionChanged(self, text):
        """FP32 or FP16 for the model that is already selected.

        Either precision can be cached on its own. Picking one that has no
        engine yet goes to the Convert tab for that precision instead of
        loading it inline.
        """
        if not self._config or self._isLoadingConfig or not text:
            return
        self._config.trt_fp16_enabled = text == "FP16"
        self._model_engine_cached = self._computeEngineCacheStatus(self._all_model_files)
        self._applyModelBadges()
        self._updateModelCardLegend()
        if self._config.model_path:
            self._updateModelInfo(self._config.model_path)   # selection changed -> refresh the card
            self._redirectToConvertIfNeeded(self._config.model_path)

    def _onModelChanged(self, text):
        if not self._config or not text:
            return
        # Always record the user's selection as the authoritative model path
        # immediately — even when a TensorRT build is still needed. Hot-swap
        # skips loading until the engine exists without reverting this path,
        # and Convert (re)applies the same path on success. Leaving it unset
        # until Convert finished was the old failure mode: a skipped/raced
        # build left config.json pointing at the previous model forever.
        # An extra entry for a model outside Model/ carries its real path.
        data = self.modelCombo.currentData()
        if isinstance(data, str) and data and os.path.basename(data) == text:
            new_path = data
        else:
            new_path = os.path.join("Model", text).replace("\\", "/")
        self._config.model_path = new_path
        self._updateModelInfo(self._config.model_path)
        self.modelNotesCard.setModel(os.path.basename(text))
        if self._redirectToConvertIfNeeded(new_path):
            return

    def _needsTrtConversion(self, model_path: str) -> bool:
        if not self._config or not model_path:
            return False
        try:
            from core.session_utils import needs_trt_build
            return needs_trt_build(self._config, model_path)
        except Exception:
            return False

    def _redirectToConvertIfNeeded(self, model_path: str) -> bool:
        """If `model_path` would need a fresh (1-5 min) TensorRT build under
        the currently active backend, send the user to the Convert tab and
        start that build there (background thread, progress bar) instead of
        letting hot-swap try an inline build. Returns True if conversion is
        needed (redirect attempted); False if the model can load as-is.

        `config.model_path` is expected to already hold `model_path` — this
        only owns the Convert-tab handoff, not the selection write.
        """
        if not self._needsTrtConversion(model_path):
            return False
        started = False
        try:
            win = self.window()
            convert_page = getattr(win, 'convertInterface', None)
            if convert_page is not None:
                if hasattr(win, 'switchTo'):
                    win.switchTo(convert_page)
                if hasattr(convert_page, 'startConversionFor'):
                    started = bool(convert_page.startConversionFor(model_path))
        except Exception as exc:
            InfoBar.error(
                t("model_trt_redirect_fail", "Could not start TensorRT conversion"),
                str(exc),
                duration=6000, isClosable=True, position=InfoBarPosition.TOP, parent=self,
            )
            return True
        if started:
            InfoBar.warning(
                t("model_trt_engine_missing", "TensorRT engine not built yet"),
                t("model_trt_engine_missing_desc",
                  "Redirecting to the Convert tab to build it — this can take 1-5 minutes. "
                  "The model will switch over automatically once it's done."),
                duration=6000, isClosable=True, position=InfoBarPosition.TOP, parent=self,
            )
        else:
            InfoBar.warning(
                t("model_trt_engine_missing", "TensorRT engine not built yet"),
                t("model_trt_convert_busy",
                  "A conversion is already running (or Convert could not start). "
                  "Selected model is saved — finish/retry conversion on the Convert tab."),
                duration=8000, isClosable=True, position=InfoBarPosition.TOP, parent=self,
            )
        return True

    def _onHudGameChanged(self, text):
        if not self._config or not text or self._isLoadingConfig:
            return
        self._config.hud_game = text
        game_data = self._loadGameJson()
        coords = game_data.get(text, "")
        self._config.hud_roi_coords = coords
        self.hudGameCard.contentLabel.setText(coords or "No coords configured")

    def _onHudModelChanged(self, text):
        if self._config and text:
            data = self.hudModelCombo.currentData()
            if isinstance(data, str) and data and os.path.basename(data) == text:
                self._config.hud_model_path = data
            else:
                self._config.hud_model_path = os.path.join("Model_Hud", text)

    def _onInferenceBackendChanged(self, text):
        if not self._config:
            return
        backend_map = {"Auto": "auto", "TensorRT": "tensorrt", "DirectML": "directml", "CPU": "cpu"}
        prev_backend = getattr(self._config, "inference_backend", "auto")
        selected_backend = backend_map.get(text, "auto")
        if prev_backend != selected_backend:
            self._config.inference_backend = selected_backend

        if not self._isLoadingConfig and (selected_backend == "directml" or prev_backend == "directml"):
            if selected_backend == "tensorrt":
                self._ensureTrtInstalled()
                if getattr(self, "_trt_installer_launched", False):
                    InfoBar.info("TensorRT Installer Launched",
                                 "Restart the app after installation completes.",
                                 duration=6000, isClosable=True,
                                 position=InfoBarPosition.TOP, parent=self)
                    self._updateInferenceBackendSubtitle()
                    return
            self._startRestartCountdown()
            return

        # Backend switched to (or stayed on) something that may now prefer
        # TensorRT as its effective provider (selected_backend itself, or
        # "auto" resolving to it) without going through the DirectML restart
        # above — this is the live hot-swap path, so redirect to convert the
        # current model instead of letting ai_loop.py's hot-swap hang on it.
        if not self._isLoadingConfig and prev_backend != selected_backend:
            self._redirectToConvertIfNeeded(self._config.model_path)
        self._updateInferenceBackendSubtitle()
        # Switching to/from TensorRT changes whether the cached-engine
        # badges (and their legend) are relevant at all.
        self._applyModelBadges()
        self._updateModelCardLegend()

    # ──────────────────────────────────────────────
    # Model Library (catalogue + downloads; the job itself lives in core/model_catalog.py)
    # ──────────────────────────────────────────────

    def _libraryController(self):
        try:
            from core import app_controller
            return app_controller
        except Exception:
            return None

    def _refreshLibrary(self, auto_refresh: bool = False) -> None:
        """Re-read the catalogue state and show it. ``auto_refresh`` lets a stale list start a background
        fetch (page opens only); a plain call is a cheap local read and never touches the network."""
        controller = self._libraryController()
        if controller is None:
            return
        try:
            snapshot = controller.get_model_catalog(auto_refresh=auto_refresh)
        except Exception:
            return
        self.libraryCard.setCatalog(snapshot)
        download = snapshot.get("download", {})
        run_id = download.get("run_id", 0)
        if self._library_seen_run is None:      # first look: do not announce a download that ended earlier
            self._library_seen_run = run_id - 1 if download.get("running") else run_id
        if download.get("done") and not download.get("running") and run_id != self._library_seen_run:
            self._library_seen_run = run_id
            self._onLibraryDownloadFinished(download)
        if self._library_user_refresh and not snapshot.get("loading"):
            self._library_user_refresh = False
            if snapshot.get("error"):
                notify(self, "warning", t("model_library_refresh_failed", "Could not refresh the catalogue"),
                       snapshot["error"])
            else:
                notify(self, "success", t("model_library_refreshed", "Catalogue updated"))
        active = bool(snapshot.get("loading") or download.get("running"))
        if active and not self._libraryTimer.isActive():
            self._libraryTimer.start()
        elif not active and self._libraryTimer.isActive():
            self._libraryTimer.stop()

    def _onLibraryTick(self) -> None:
        self._refreshLibrary()

    def _onLibraryRefresh(self) -> None:
        controller = self._libraryController()
        if controller is None:
            return
        self._library_user_refresh = True
        controller.refresh_model_catalog()
        self._refreshLibrary()

    def _onLibraryDownload(self, file_name: str) -> None:
        controller = self._libraryController()
        if controller is None:
            return
        result = controller.start_model_download(file_name)
        if not result.get("ok"):
            notify(self, "warning", t("model_download_failed", "Download failed"),
                   self._libraryReasonText(result.get("reason", "")))
        self._refreshLibrary()

    def _onLibraryCancel(self) -> None:
        controller = self._libraryController()
        if controller is not None:
            controller.cancel_model_download()

    def _libraryReasonText(self, reason: str) -> str:
        if reason == "not_found":
            return t("model_download_reason_not_found", "That model is no longer in the catalogue.")
        if reason == "already_running":
            return t("model_download_reason_already_running", "Another download is already running.")
        if reason == "already_downloaded":
            return t("model_download_reason_already_downloaded", "That model is already downloaded.")
        if reason == "name_conflict":
            return t("model_download_reason_name_conflict",
                     "A different file with this name is already in the model folder.")
        if reason == "needs_newer_app":
            return t("model_download_reason_needs_newer_app", "This model needs a newer version of Axiom.")
        return reason

    def _onLibraryDownloadFinished(self, download: dict) -> None:
        file_name = download.get("file", "")
        if download.get("success"):
            notify(self, "success", t("model_downloaded_title", "Model downloaded"),
                   _format(t("model_downloaded_desc", "{file} is in your model list. Pick it above to use it."),
                           file=file_name))
            # The model lists pick the new file up. The selection is left alone on purpose: selecting a
            # model can start a TensorRT build, and that should be the user's decision.
            if self._config:
                self._loadFromConfig(devices=True)
        elif download.get("message") == "cancelled":
            notify(self, "info", t("model_download_cancelled", "Download cancelled"), file_name)
        else:
            notify(self, "error", t("model_download_failed", "Download failed"),
                   f"{file_name}: {download.get('message', '')}")

    # ──────────────────────────────────────────────
    # Retranslate
    # ──────────────────────────────────────────────

    def retranslateUi(self):
        super().retranslateUi()
        self.modelGroup.titleLabel.setText(t("model_settings"))
        self.modelSearchCard.titleLabel.setText(t("model_search", "Search Models"))
        self.modelSearchCard.contentLabel.setText(t("model_search_desc", "Filter the model list below by filename"))
        self.modelSearchEdit.setPlaceholderText(t("model_search_placeholder", "Search models…"))
        self.modelCard.titleLabel.setText(t("model"))
        self._updateModelCardLegend()
        self.modelInfoCard.titleLabel.setText(t("model_info", "Model Info"))
        self.inferenceBackendCard.titleLabel.setText(t("inference_backend"))
        self._updateInferenceBackendSubtitle()
        self.openModelFolderCard.titleLabel.setText(t("open_model_folder"))
        self.openModelFolderBtn.setText(t("open_model_folder"))
        self.libraryCard.retranslateUi()
        self.hudModelGroup.titleLabel.setText("Model HUD Settings")
        self.hudGameCard.titleLabel.setText("Game Profile")
        self.hudModelCard.titleLabel.setText("HUD Model")
