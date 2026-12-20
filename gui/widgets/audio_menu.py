"""Audio button in the toolbar: the one place playback is picked.

Relists on every open. Only Rescan sees hardware plugged in since launch.
"""
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (QApplication, QComboBox, QFormLayout, QFrame,
                             QHBoxLayout, QPushButton, QToolButton)

from gui import icons, theme
from gui.services import audio_devices


_SYSTEM_DEFAULT_ENTRY = -1


class AudioPanel(QFrame):
    """The dropdown. A Popup window: a click outside or Esc closes it."""

    def __init__(self, app_state, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.app_state = app_state
        self.setObjectName("audioPanel")
        t = theme.colors()
        self.setStyleSheet(
            f"QFrame#audioPanel {{ background-color: {t['panel']}; "
            f"border: 1px solid {t['border']}; "
            f"border-radius: {t['radius_card']}; }}")
        form = QFormLayout(self)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(8)
        self.output_combo = QComboBox()
        self.output_combo.setAccessibleName("Output")
        self.output_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.output_combo.currentIndexChanged.connect(self._on_output_changed)
        form.addRow("Output", self.output_combo)
        self.rescan_btn = QPushButton(" Rescan devices")   # space after the icon
        self.rescan_btn.setIcon(icons.restart())
        self.rescan_btn.setToolTip(
            "Find devices plugged in, or a new system default, since "
            "Parrot.py started")
        self.rescan_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.rescan_btn.clicked.connect(self._on_rescan_clicked)
        rescan_row = QHBoxLayout()
        rescan_row.addWidget(self.rescan_btn)
        rescan_row.addStretch()
        form.addRow("", rescan_row)

    def keyPressEvent(self, event):
        """Esc puts focus back on the Audio button, like a menu button."""
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.parentWidget().setFocus(Qt.FocusReason.PopupFocusReason)
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        """Qt replays the press that closes a popup, so clicking Audio to close
        the panel reopened it. Swallow it on the button only."""
        button = self.parentWidget()
        on_button = button.rect().contains(
            button.mapFromGlobal(event.globalPosition().toPoint()))
        self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay,
                          on_button and not self.rect().contains(
                              event.position().toPoint()))
        super().mousePressEvent(event)

    def open_below(self):
        self._fill_output_combo()
        self._place()
        self.show()
        self.output_combo.setFocus()

    def _place(self):
        """Fit to content, right-aligned under the button, on screen."""
        button = self.parentWidget()
        screen = button.screen().availableGeometry()
        self.layout().activate()
        self.resize(self.sizeHint())
        corner = button.mapToGlobal(QPoint(button.width(), button.height()))
        x = max(screen.left(), corner.x() - self.width())
        y = min(corner.y() + 2, screen.bottom() - self.height())
        self.move(x, y)

    def _fill_output_combo(self):
        combo = self.output_combo
        default_name = audio_devices.device_name(
            audio_devices.system_default_index())
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(f"System default ({default_name})" if default_name
                      else "System default", _SYSTEM_DEFAULT_ENTRY)
        for i, device_name in audio_devices.output_devices():
            combo.addItem(device_name, i)
        combo.setCurrentIndex(0 if audio_devices.following_system_default()
                              else combo.findData(audio_devices.output_index))
        combo.setMaxVisibleItems(combo.count())
        combo.blockSignals(False)

    def _on_rescan_clicked(self):
        """Blocks the UI ~340 ms on Windows, so repaint the button first."""
        # Disabling drops focus; give it back only if Tab put it there
        had_focus = self.rescan_btn.hasFocus()
        self.rescan_btn.setText(" Rescanning...")
        self.rescan_btn.setEnabled(False)
        self.rescan_btn.repaint()
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.BusyCursor))
        try:
            audio_devices.rescan()
        finally:
            QApplication.restoreOverrideCursor()
            self.rescan_btn.setText(" Rescan devices")
            self.rescan_btn.setEnabled(True)
        self._fill_output_combo()
        self._place()
        self.app_state.audio_devices_changed.emit()
        if had_focus:
            self.rescan_btn.setFocus()

    def _on_output_changed(self, _index):
        entry = self.output_combo.currentData()
        if entry is None:
            return
        if entry == _SYSTEM_DEFAULT_ENTRY:
            audio_devices.follow_system_default()
        else:
            audio_devices.set_output(entry)
        self.app_state.audio_devices_changed.emit()


class AudioMenu(QToolButton):

    def __init__(self, app_state, parent=None):
        super().__init__(parent)
        self.setText("Audio")
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName("Audio devices")
        self.setAccessibleDescription("Opens the playback device panel")
        self.panel = AudioPanel(app_state, self)
        self.clicked.connect(self.panel.open_below)
        app_state.audio_devices_changed.connect(self.refresh_tooltip)
        self.refresh_tooltip()

    def refresh_tooltip(self):
        self.setToolTip(f"Playback: {audio_devices.output_name() or 'none'}")
