"""Shows the "something went wrong" notice for an uncaught exception, from any thread.

``core.crash_handlers`` calls its notifier on whichever thread the exception happened on. Touching a widget from
there would itself be a bug, so this QObject lives on the GUI thread and the notifier only emits a signal: Qt
delivers it to the GUI thread (queued connection) and the InfoBar is built there.
"""
from __future__ import annotations

from PyQt6.QtCore import QObject, Qt, pyqtSignal

from .notify import notify


class CrashNotifier(QObject):
    message = pyqtSignal(str, str)

    def __init__(self, window):
        super().__init__(window)                   # parented to the window: lives on (and dies with) the GUI thread
        self._window = window
        self.message.connect(self._show, Qt.ConnectionType.QueuedConnection)

    def post(self, title: str, text: str) -> None:
        """Safe from any thread."""
        self.message.emit(title, text)

    def _show(self, title: str, text: str) -> None:
        try:
            notify(self._window, "error", title, text)
        except Exception:                          # noqa: BLE001 - a notice about an error must never raise another
            pass
