# convert_page.py
"""TensorRT engine conversion page — convert ONNX models to .engine caches."""

import logging
import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QFileDialog
from qfluentwidgets import (
    ComboBox,
    FluentIcon, PrimaryPushButton, PushButton, BodyLabel, CaptionLabel,
    TextEdit, IndeterminateProgressBar, InfoBar, InfoBarPosition, SearchLineEdit,
)
from ..components.ui_kit import SettingCard, SettingCardGroup

from core.paths import list_onnx, project_root, src_dir
from ..base_page import BasePage
from ..language_manager import t

logger = logging.getLogger(__name__)


class ConvertPage(BasePage):
    """ONNX → TensorRT engine conversion."""

    def __init__(self, parent=None):
        super().__init__("tab_convert", parent)
        self._config = None
        # Tracks whether the LAST showRemoteConversionState() call saw a
        # build in progress — lets that method tell "just started" from
        # "still running" without window.py needing to know anything about
        # this page's internals. See showRemoteConversionState()'s own
        # docstring.
        self._remote_conversion_active = False
        self._all_model_files = []  # master (name, abs_path) list; modelSearchEdit filters a view of this
        self._src_dir = src_dir()
        self._project_root = project_root()
        self._model_dir = os.path.join(self._project_root, "Model")
        self._cache_dir = os.path.join(self._project_root, "trt_cache")
        self._draftTouched = False
        self._initWidgets()
        self._initLayout()
        self._connectSignals()
        self._refreshModelList()

    def setConfig(self, config):
        self._config = config
        if config is None:
            return
        # Model and precision here are a draft for the next build (the config is only written when
        # a build succeeds), so once the user has picked something the 1 s sync tick must not put
        # the saved values back under their hands. It follows the config again after a build.
        if self._draftTouched:
            return
        self._setPrecision(bool(getattr(config, 'trt_fp16_enabled', True)))
        model_path = getattr(config, 'model_path', '')
        model_name = os.path.basename(model_path or "")
        idx = self.modelCombo.findText(model_name)
        if idx >= 0:
            self.modelCombo.setCurrentIndex(idx)
        elif model_path and os.path.isfile(model_path):
            self.modelCombo.addItem(model_name, userData=model_path)
            self.modelCombo.setCurrentIndex(self.modelCombo.count() - 1)

    def _initWidgets(self):
        # === Conversion settings ===
        self.convertGroup = SettingCardGroup(
            t("trt_convert_settings", "Engine Conversion"), self.scrollWidget)

        # Search box — a plain filter over modelCombo's item list, not an
        # editable combo, so there's no risk of a stray Enter press adding
        # a phantom entry that doesn't correspond to a real .onnx file.
        self.modelSearchEdit = SearchLineEdit()
        self.modelSearchEdit.setPlaceholderText(t("model_search_placeholder", "Search models…"))
        self.modelSearchEdit.setMinimumWidth(240)
        self.modelSearchCard = SettingCard(
            FluentIcon.SEARCH,
            t("model_search", "Search Models"),
            t("model_search_desc", "Filter the model list below by filename"),
            self.convertGroup,
        )
        self.modelSearchCard.hBoxLayout.addWidget(self.modelSearchEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.modelSearchCard.hBoxLayout.addSpacing(16)

        # Model selector card (combo + browse)
        self.modelCombo = ComboBox()
        self.modelCombo.setMinimumWidth(240)
        self.browseBtn = PushButton(t("trt_browse", "Browse"))
        self.browseBtn.setIcon(FluentIcon.FOLDER)
        self.modelCard = SettingCard(
            FluentIcon.DOCUMENT,
            t("trt_source_model", "Source ONNX Model"),
            t("trt_source_model_desc", "Select the .onnx model to compile into a TensorRT engine."),
            self.convertGroup,
        )
        self.modelCard.hBoxLayout.addWidget(self.modelCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.modelCard.hBoxLayout.addSpacing(8)
        self.modelCard.hBoxLayout.addWidget(self.browseBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.modelCard.hBoxLayout.addSpacing(16)

        # Precision — FP32 or FP16. Both can be built and then chosen on the Model page.
        self.precisionCombo = ComboBox()
        self.precisionCombo.addItems(["FP32", "FP16"])
        self.precisionCombo.setCurrentText("FP16")
        self.precisionCombo.setMinimumWidth(120)
        self.precisionCard = SettingCard(
            FluentIcon.SPEED_HIGH,
            t("trt_precision", "Precision"),
            t("trt_precision_desc", "FP16 is ~2× faster on RTX GPUs. FP32 is full precision. Either engine can be selected later with the model."),
            self.convertGroup,
        )
        self.precisionCard.hBoxLayout.addWidget(self.precisionCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.precisionCard.hBoxLayout.addSpacing(16)

        # Workspace budget
        self.workspaceCombo = ComboBox()
        self.workspaceCombo.addItems(["1024", "2048", "4096", "8192"])
        self.workspaceCombo.setCurrentText("2048")
        self.workspaceCard = SettingCard(
            FluentIcon.SPEED_MEDIUM,
            t("trt_workspace", "Builder Workspace"),
            t("trt_workspace_desc", "GPU memory budget for the build, in MiB. Increase for larger models."),
            self.convertGroup,
        )
        self.workspaceCard.hBoxLayout.addWidget(self.workspaceCombo, 0, Qt.AlignmentFlag.AlignRight)
        self.workspaceCard.hBoxLayout.addSpacing(16)

        # Output dir card with Convert button
        self.convertBtn = PrimaryPushButton(t("trt_convert", "Convert"))
        self.convertBtn.setIcon(FluentIcon.SYNC)
        self.outputCard = SettingCard(
            FluentIcon.FOLDER,
            t("trt_output", "Output Cache Directory"),
            self._cache_dir,
            self.convertGroup,
        )
        # Shown only while a build runs. One engine builds (core/app_controller.py); this page and the web client
        # both start, watch and cancel the same job.
        self.cancelBtn = PushButton(t("trt_cancel", "Cancel"))
        self.cancelBtn.setVisible(False)
        self.outputCard.hBoxLayout.addWidget(self.cancelBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.outputCard.hBoxLayout.addSpacing(8)
        self.outputCard.hBoxLayout.addWidget(self.convertBtn, 0, Qt.AlignmentFlag.AlignRight)
        self.outputCard.hBoxLayout.addSpacing(16)

        # === Build log ===
        self.progressBar = IndeterminateProgressBar(self)
        self.progressBar.setVisible(False)

        self.logLabel = BodyLabel(t("trt_build_log", "Build Log"))
        self.logLabel.setStyleSheet("font-weight: bold; margin-top: 8px;")

        self.logView = TextEdit()
        self.logView.setReadOnly(True)
        self.logView.setMinimumHeight(220)
        self.logView.setPlaceholderText(
            t("trt_log_placeholder",
              "Conversion output will appear here. First build can take 1–5 minutes.")
        )

        self.hintLabel = CaptionLabel(
            t("trt_convert_hint",
              "The engine is cached in trt_cache/. On the next app launch, TensorRT "
              "loads it in under a second instead of rebuilding.")
        )
        self.hintLabel.setWordWrap(True)

    def _initLayout(self):
        self.convertGroup.addSettingCard(self.modelSearchCard)
        self.convertGroup.addSettingCard(self.modelCard)
        self.convertGroup.addSettingCard(self.precisionCard)
        self.convertGroup.addSettingCard(self.workspaceCard)
        self.convertGroup.addSettingCard(self.outputCard)
        self.addContent(self.convertGroup)

        logWidget = QWidget()
        logWidget.setStyleSheet("background: transparent;")
        logLayout = QVBoxLayout(logWidget)
        logLayout.setContentsMargins(16, 8, 16, 8)
        logLayout.setSpacing(8)
        logLayout.addWidget(self.progressBar)
        logLayout.addWidget(self.logLabel)
        logLayout.addWidget(self.logView)
        logLayout.addWidget(self.hintLabel)
        self.scrollLayout.addWidget(logWidget)

        self.scrollLayout.addStretch(1)

    def _connectSignals(self):
        self.modelSearchEdit.textChanged.connect(self._onModelSearchChanged)
        # `activated` fires only for the user's own pick, never for programmatic changes.
        self.modelCombo.activated.connect(self._markDraftTouched)
        self.precisionCombo.activated.connect(self._markDraftTouched)
        self.browseBtn.clicked.connect(self._onBrowse)
        self.convertBtn.clicked.connect(self._onConvert)
        self.cancelBtn.clicked.connect(self._onCancel)

    def _refreshModelList(self):
        """Rebuild the master (name, abs_path) list and show all of them
        (unfiltered) in modelCombo. _onModelSearchChanged() is the only
        thing that narrows it to a subset afterward."""
        self._all_model_files = [(name, os.path.join(self._model_dir, name)) for name in list_onnx(self._model_dir)]
        self.modelCombo.clear()
        for name, path in self._all_model_files:
            self.modelCombo.addItem(name, userData=path)

    def _onModelSearchChanged(self, query: str):
        """Live-filter modelCombo to entries matching `query` (case-
        insensitive substring) — but never hide whatever was already
        selected (including a file picked via Browse from outside Model/,
        which self._all_model_files doesn't include), so typing a search
        can only narrow what else is selectable."""
        if not self._all_model_files:
            return
        query = (query or '').strip().lower()
        current_path = self.modelCombo.currentData()
        current_name = os.path.basename(current_path) if current_path else self.modelCombo.currentText()

        self.modelCombo.blockSignals(True)
        self.modelCombo.clear()
        matched_current = not current_name
        for name, path in self._all_model_files:
            if not query or query in name.lower():
                self.modelCombo.addItem(name, userData=path)
                if name.lower() == current_name.lower():
                    matched_current = True
        if not matched_current and current_name:
            self.modelCombo.addItem(current_name, userData=current_path)
        idx = self.modelCombo.findText(current_name)
        if idx >= 0:
            self.modelCombo.setCurrentIndex(idx)
        self.modelCombo.blockSignals(False)

    def _resolveModelPath(self) -> str | None:
        data = self.modelCombo.currentData()
        if data:
            return data
        text = self.modelCombo.currentText().strip()
        if not text:
            return None
        if os.path.isabs(text):
            return text if os.path.isfile(text) else None
        candidate = os.path.join(self._model_dir, text)
        return candidate if os.path.isfile(candidate) else None

    def selectModelForConversion(self, model_path: str) -> None:
        """Select `model_path` in the model combo, adding it if it isn't
        already listed. `model_path` may be relative (e.g. "Model/x.onnx",
        as model_page.py stores it) or absolute."""
        abs_path = model_path if os.path.isabs(model_path) else os.path.join(
            self._project_root, model_path)
        name = os.path.basename(abs_path)
        idx = self.modelCombo.findText(name)
        if idx >= 0:
            self.modelCombo.setCurrentIndex(idx)
        else:
            self.modelCombo.addItem(name, userData=abs_path)
            self.modelCombo.setCurrentIndex(self.modelCombo.count() - 1)

    def _fp16Selected(self) -> bool:
        return self.precisionCombo.currentText() == "FP16"

    def _setPrecision(self, fp16: bool) -> None:
        self.precisionCombo.setCurrentText("FP16" if fp16 else "FP32")

    def startConversionFor(self, model_path: str | None = None) -> bool:
        """Public entry point for other pages: select `model_path` (if given)
        then start conversion, as if the user clicked Convert. Used by
        ModelPage's model/backend selectors to redirect here automatically
        when the selected model has no cached TensorRT engine yet.

        Precision follows config.trt_fp16_enabled, which the Model page sets
        from its own FP32/FP16 combo before calling this.

        Returns True if a build was actually started, False if one was already
        running / the path couldn't be resolved (so callers can surface a real
        error instead of claiming a build began).
        """
        if self._remote_conversion_active:
            return False
        if self._config is not None:
            self._setPrecision(bool(getattr(self._config, 'trt_fp16_enabled', True)))
        if model_path:
            self.selectModelForConversion(model_path)
        return self._startBuild()

    def showRemoteConversionState(self, status: dict) -> None:
        """Shows the state of the one TensorRT build (core/app_controller.py), whoever started it.

        window.py polls app_controller.get_conversion_status() once a second and calls this with each state; the
        page's own Convert button and the web client's both start that same job, so a build looks the same here
        however it began (before, the page ran a second, independent build engine: a local and a remote build could
        run at once, there was no way to cancel either, and the first to finish un-paused inference for the other).

        Purely a renderer: it never starts a build, and never re-applies config.model_path / trt_fp16_enabled or
        saves - the build thread already did that on success (or restored the selection on failure/cancel);
        window.py's _refreshAllPages() pulls the result into every page once ``status["done"]`` arrives.
        """
        is_running = bool(status.get("running"))
        just_started = not self._remote_conversion_active
        self._remote_conversion_active = is_running

        if just_started and is_running:
            model_path = status.get("model_path") or ""
            if model_path:
                try:
                    self.selectModelForConversion(model_path)
                except Exception:
                    logger.debug("could not select the model being built", exc_info=True)
            self.logView.clear()
            name = os.path.basename(model_path) or "unknown model"
            if status.get("source") == "web":
                self.logView.append(f"→ Build requested from the Web Control panel ({name})")
            else:
                self.logView.append(f"→ Converting {name} (fp16={bool(status.get('fp16', True))}, "
                                    f"workspace={status.get('workspace_mb', 2048)} MiB)")

        self.progressBar.setVisible(is_running)
        self.convertBtn.setEnabled(not is_running)
        self.convertBtn.setText(
            t("trt_converting", "Converting…") if is_running else t("trt_convert", "Convert"))
        self.cancelBtn.setVisible(is_running)
        if just_started and is_running:
            self.cancelBtn.setEnabled(True)
        self.modelCombo.setEnabled(not is_running)
        self.precisionCombo.setEnabled(not is_running)
        self.browseBtn.setEnabled(not is_running)

        for line in status.get("log_lines") or []:
            self.logView.append(line)

        if status.get("done") and not is_running:
            self._draftTouched = False             # the page follows the saved selection again
            success = bool(status.get("success"))
            message = status.get("message") or ""
            if success:
                self.logView.append(f"✓ Done. Engine cache written to: {message}")
                InfoBar.success(
                    t("trt_convert_ok", "Conversion complete"),
                    message, duration=6000, isClosable=True,
                    position=InfoBarPosition.TOP, parent=self,
                )
            elif status.get("cancelled"):
                self.logView.append("↩ Cancelled.")
                InfoBar.warning(
                    t("trt_convert_cancelled", "Conversion cancelled"),
                    message, duration=5000, isClosable=True,
                    position=InfoBarPosition.TOP, parent=self,
                )
            else:
                self.logView.append(f"✗ {message}")
                InfoBar.error(
                    t("trt_convert_fail", "Conversion failed"),
                    message, duration=8000, isClosable=True,
                    position=InfoBarPosition.TOP, parent=self,
                )

    # === Callbacks ===
    def _onBrowse(self):
        start_dir = self._model_dir if os.path.isdir(self._model_dir) else self._project_root
        path, _ = QFileDialog.getOpenFileName(
            self, t("trt_select_onnx", "Select ONNX Model"),
            start_dir, "ONNX Models (*.onnx)")
        if path:
            idx = self.modelCombo.findText(os.path.basename(path))
            if idx >= 0:
                self.modelCombo.setCurrentIndex(idx)
            else:
                self.modelCombo.addItem(os.path.basename(path), userData=path)
                self.modelCombo.setCurrentIndex(self.modelCombo.count() - 1)

    def _onConvert(self):
        self._startBuild()

    def _startBuild(self) -> bool:
        """Ask the engine to build the selected model. Returns whether a build was started."""
        if self._remote_conversion_active:
            return False
        onnx_path = self._resolveModelPath()
        if not onnx_path:
            InfoBar.error(
                t("trt_no_model", "No model selected"),
                t("trt_no_model_desc", "Pick a valid .onnx file first."),
                duration=4000, isClosable=True, position=InfoBarPosition.TOP, parent=self,
            )
            return False
        if self._config is None:
            return False
        fp16 = self._fp16Selected()
        try:
            workspace_mb = int(self.workspaceCombo.currentText())
        except ValueError:
            workspace_mb = 2048
        from core import app_controller
        result = app_controller.start_conversion(self._config, onnx_path, fp16=fp16, workspace_mb=workspace_mb,
                                                 source="local")
        if not result.get("ok"):
            reason = str(result.get("reason") or "")
            text = (t("trt_already_running", "A build is already running.") if reason == "already_running"
                    else result.get("detail") or reason or t("trt_no_model_desc", "Pick a valid .onnx file first."))
            InfoBar.error(t("trt_convert_fail", "Conversion failed"), text, duration=6000, isClosable=True,
                          position=InfoBarPosition.TOP, parent=self)
            return False
        # Show it at once instead of on the window's next one-second look at the engine.
        try:
            self.window()._onRemoteConvertTick()
        except Exception:
            logger.debug("immediate engine sync failed", exc_info=True)
        return True

    def _onCancel(self):
        from core import app_controller
        self.cancelBtn.setEnabled(False)
        self.logView.append("→ Cancelling…")
        result = app_controller.cancel_conversion()
        if not result.get("ok"):
            self.cancelBtn.setEnabled(True)

    def _markDraftTouched(self, *_):
        self._draftTouched = True

    def retranslateUi(self):
        super().retranslateUi()
        self.convertGroup.titleLabel.setText(t("trt_convert_settings", "Engine Conversion"))
        self.cancelBtn.setText(t("trt_cancel", "Cancel"))
        self.modelSearchCard.titleLabel.setText(t("model_search", "Search Models"))
        self.modelSearchCard.contentLabel.setText(t("model_search_desc", "Filter the model list below by filename"))
        self.modelSearchEdit.setPlaceholderText(t("model_search_placeholder", "Search models…"))
        self.modelCard.titleLabel.setText(t("trt_source_model", "Source ONNX Model"))
        self.modelCard.contentLabel.setText(t("trt_source_model_desc", "Select the .onnx model to compile into a TensorRT engine."))
        self.browseBtn.setText(t("trt_browse", "Browse"))
        self.precisionCard.titleLabel.setText(t("trt_precision", "Precision"))
        self.precisionCard.contentLabel.setText(t(
            "trt_precision_desc",
            "FP16 is ~2× faster on RTX GPUs. FP32 is full precision. Either engine can be selected later with the model.",
        ))
        self.workspaceCard.titleLabel.setText(t("trt_workspace", "Builder Workspace"))
        self.workspaceCard.contentLabel.setText(t("trt_workspace_desc", "GPU memory budget for the build, in MiB. Increase for larger models."))
        self.outputCard.titleLabel.setText(t("trt_output", "Output Cache Directory"))
        self.logLabel.setText(t("trt_build_log", "Build Log"))
        self.logView.setPlaceholderText(
            t("trt_log_placeholder",
              "Conversion output will appear here. First build can take 1–5 minutes.")
        )
        self.hintLabel.setText(
            t("trt_convert_hint",
              "The engine is cached in trt_cache/. On the next app launch, TensorRT "
              "loads it in under a second instead of rebuilding.")
        )
        if not self._remote_conversion_active:
            self.convertBtn.setText(t("trt_convert", "Convert"))
