"""
Base Page for Axiom GUI
Provides a base page class with large title and smooth scroll area.
"""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QFrame
from qfluentwidgets import SmoothScrollArea, TitleLabel, FluentWindow, FluentIcon
from .components.advanced import AdvancedVisibility
from .components.columns import TwoColumnBand
from core import ui_style, ui_layout
from .components.ui_kit import SettingCardGroup, SwitchSettingCard, is_group

class BasePage(QWidget):
    """
    Base page with a large title and smooth scroll area.
    Implements the iOS-like 'Large Title' behavior.
    """
    
    def __init__(self, titleKey: str, parent=None):
        super().__init__(parent)
        from .language_manager import t
        self.titleKey = titleKey
        self.pageTitle = t(titleKey)
        # Advanced cards (see components/advanced.py): hidden unless the global switch is on.
        # Before a Config is bound nothing is hidden, so there is no flash of missing settings.
        self._advanced = AdvancedVisibility(self._advancedOn)
        self.advancedSwitchCard = None
        self.setStyleSheet("background: transparent;")
        
        # Main layout
        self.mainLayout = QVBoxLayout(self)
        self.mainLayout.setContentsMargins(0, 0, 0, 0)
        self.mainLayout.setSpacing(0)
        
        # Scroll Area
        self.scrollArea = SmoothScrollArea(self)
        self.scrollArea.setWidgetResizable(True)
        self.scrollArea.setFrameShape(QFrame.Shape.NoFrame)
        self.scrollArea.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scrollArea.setViewportMargins(0, 0, 0, 0)
        if ui_style.is_glass():
            from .components.glass import SCROLL_AREA_QSS, SCROLL_VIEWPORT_QSS
            self.scrollArea.setStyleSheet(SCROLL_AREA_QSS)
            self.scrollArea.viewport().setStyleSheet(SCROLL_VIEWPORT_QSS)
        else:
            self.scrollArea.setStyleSheet("background: transparent; border: none;")
        
        # Content Widget inside Scroll Area
        self.scrollWidget = QWidget()
        self.scrollWidget.setStyleSheet("background: transparent;")
        self.scrollLayout = QVBoxLayout(self.scrollWidget)
        _m = ui_style.metrics()
        self.scrollLayout.setContentsMargins(*_m["page_margins"])
        self.scrollLayout.setSpacing(20)
        self._band = None            # the TwoColumnBand currently collecting groups
        self._bands = []             # every band of this page (content-width cap, glass look only)
        self._baseMargins = tuple(_m["page_margins"])
        
        # Large Title
        self.largeTitleLabel = TitleLabel(self.pageTitle, self.scrollWidget)
        # Apply custom font styling if needed, but TitleLabel is usually good
        # We might want it even bigger/bolder
        font = self.largeTitleLabel.font()
        font.setPixelSize(_m["title_px"])
        if _m["title_bold"]:
            font.setBold(True)
        else:
            font.setWeight(font.Weight.DemiBold)
        self.largeTitleLabel.setFont(font)
        
        self.scrollLayout.addWidget(self.largeTitleLabel)
        
        self.scrollArea.setWidget(self.scrollWidget)
        self.mainLayout.addWidget(self.scrollArea)
        
        # Connect scroll signal
        self.scrollArea.verticalScrollBar().valueChanged.connect(self._onScroll)
        
    # ── content width cap (glass): a lone group or one-column page must not stretch over a wide window ──
    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._applyContentCap()

    def _applyContentCap(self) -> None:
        if not self._bands:
            return
        multi = any(b.visibleGroupCount() >= 2 for b in self._bands)
        l0, t0, r0, b0 = self._baseMargins
        left, right = ui_layout.side_margins(self.scrollArea.viewport().width(), l0, r0, ui_layout.content_cap(multi))
        cur = self.scrollLayout.contentsMargins()
        if (cur.left(), cur.right()) != (left, right):
            self.scrollLayout.setContentsMargins(left, t0, right, b0)

    def _onScroll(self, value):
        """
        Handle scroll events to toggle the window title.
        """
        # Threshold to switch title location (approx header height)
        threshold = 50 
        
        window = self.window()
        if isinstance(window, FluentWindow):
            if value > threshold:
                if window.titleBar.titleLabel.text() != self.pageTitle:
                    window.titleBar.titleLabel.setText(self.pageTitle)
            else:
                if window.titleBar.titleLabel.text() != "Axiom":
                    window.titleBar.titleLabel.setText("Axiom")
                    
    # ── global "Show advanced settings" ───────────────────────────────
    def _advancedOn(self) -> bool:
        cfg = getattr(self, '_config', None)
        return True if cfg is None else bool(getattr(cfg, 'show_advanced_settings', True))

    def markAdvanced(self, *widgets) -> None:
        """Cards (or whole groups) that only show while the global switch is on."""
        self._advanced.register(*widgets)

    def markAdvancedAttrs(self, *names: str) -> None:
        """Same, by attribute name; names this page does not have are skipped."""
        self._advanced.register_names(self, names)

    def addAdvancedSwitch(self) -> None:
        """The shared header switch, right under the page title. One persisted setting for the
        whole app: any page's switch (or the Web Control one) changes them all."""
        from .language_manager import t
        card = SwitchSettingCard(
            FluentIcon.SETTING, t("show_advanced_settings", "Show advanced settings"),
            t("show_advanced_settings_desc",
              "Also show fine-tuning options. Hidden options keep their values."),
            parent=self.scrollWidget)
        card.checkedChanged.connect(self._onAdvancedToggled)
        if ui_style.is_glass():
            panel = SettingCardGroup("", self.scrollWidget)      # frame-only group around the one row
            panel.addSettingCard(card)
            self.scrollLayout.insertWidget(1, panel)
        else:
            self.scrollLayout.insertWidget(1, card)
        self.advancedSwitchCard = card
        self.applyAdvanced()

    def applyAdvanced(self) -> None:
        """Show/hide the advanced cards and sync the switch to the config (no signal, no write)."""
        card = self.advancedSwitchCard
        if card is not None:
            on = self._advancedOn()
            if bool(card.isChecked()) != on:
                card.blockSignals(True)
                card.setChecked(on)
                card.blockSignals(False)
        self._advanced.apply()

    def _onAdvancedToggled(self, checked: bool) -> None:
        cfg = getattr(self, '_config', None)
        if cfg is not None:
            cfg.show_advanced_settings = bool(checked)
        win = self.window()
        if hasattr(win, 'applyAdvancedSettings'):
            win.applyAdvancedSettings()
        else:
            self.applyAdvanced()

    def addContent(self, widget: QWidget):
        """Add a widget to the scrollable content area.

        Consecutive setting groups share one ``TwoColumnBand`` (two columns on a wide page, one on a
        narrow one); any other widget is full width and ends the band.
        """
        if is_group(widget):
            if self._band is None:
                self._band = TwoColumnBand(self.scrollWidget)
                self._band.reflowed.connect(self._applyContentCap)
                self._bands.append(self._band)
                self.scrollLayout.addWidget(self._band)
            self._band.addGroup(widget)
            return
        self._band = None
        self.scrollLayout.addWidget(widget)

    def addLayout(self, layout):
        """Add a layout to the scrollable content area."""
        self._band = None
        self.scrollLayout.addLayout(layout)

    def retranslateUi(self):
        """Update localized text."""
        from .language_manager import t
        self.pageTitle = t(self.titleKey)
        self.largeTitleLabel.setText(self.pageTitle)
        if self.advancedSwitchCard is not None:
            self.advancedSwitchCard.titleLabel.setText(t("show_advanced_settings", "Show advanced settings"))
            self.advancedSwitchCard.contentLabel.setText(t(
                "show_advanced_settings_desc", "Also show fine-tuning options. Hidden options keep their values."))
