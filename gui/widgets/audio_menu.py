"""Audio button in the toolbar: the one place mics and playback are picked.

Just "Audio" on the button, names are too long for the toolbar. Panel is a
form, Recording and Playback, like Audacity's device prefs, so new settings are
new rows. Standard controls only, for standard keys. Lists show every device
in full, no scrolling to see what's picked.

Additional mics are rare, so collapsed by default, but the toggle counts
ticked ones so none records unseen.

Relists on every open. Only Rescan sees hardware plugged in after launch, see
`audio_devices.rescan()`.

The mic rows are MicPicker, which the record screen also shows before the
first take: same controls, same settings, two places to reach them.
"""
from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QComboBox,
                             QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QPushButton,
                             QToolButton, QVBoxLayout, QWidget)

from gui import components, icons, theme
from gui.services import audio_devices


_EXTRAS_TIP = ("Record from these at the same time as the microphone above, "
               "each to its own file.\n"
               "Listening uses only the microphone above.")


def _combo(accessible_name):
    combo = QComboBox()
    combo.setAccessibleName(accessible_name)
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    return combo


def _fill(combo, devices, current):
    combo.blockSignals(True)
    combo.clear()
    for i, name in devices:
        combo.addItem(name, i)
    combo.setCurrentIndex(combo.findData(current))
    # The open list shows every device, not 10 and a scrollbar.
    combo.setMaxVisibleItems(max(10, len(devices)))
    combo.blockSignals(False)


class MicPicker(QWidget):
    """Microphone, and additional microphones under a toggle with Rescan beside
    it. Picks are saved as they are made.

    ``one_line`` puts all three on one row, for a full-width screen; the Audio
    panel keeps two, since Playback sits beside it. ``max_rows`` caps the
    extras list, which scrolls past it: on a screen, every row of a long device
    list would push the rest of the page off the window.
    """

    resized = pyqtSignal()      # the extras list was shown, hidden or refilled
    rescanned = pyqtSignal()    # devices relisted; outputs may have moved too

    def __init__(self, app_state, one_line=False, max_rows=None, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self._max_rows = max_rows
        self.mic_combo = _combo("Microphone")
        self.mic_combo.currentIndexChanged.connect(self._on_mic)
        self.extras = QListWidget()
        self.extras.setAccessibleName("Additional microphones")
        self.extras.setToolTip(_EXTRAS_TIP)
        self.extras.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.extras.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.extras.itemChanged.connect(self._on_extras)
        # Clicking anywhere on a row ticks it, not just the box: selecting a
        # row means nothing here.
        self._pressed_state = None
        self.extras.itemPressed.connect(
            lambda item: setattr(self, "_pressed_state", item.checkState()))
        self.extras.itemClicked.connect(self._on_row_clicked)
        self.extras_toggle = components.disclosure(
            "Additional microphones", self.extras, _EXTRAS_TIP)
        self.extras_toggle.toggled.connect(self._on_extras_toggled)
        self.rescan_btn = QPushButton(" Rescan devices")   # gap, as " Play"
        self.rescan_btn.setIcon(icons.restart())
        self.rescan_btn.setToolTip(
            "Find devices plugged in since Parrot.py started")
        self.rescan_btn.clicked.connect(self._rescan)
        # Like every button here: Tab reaches it, a click doesn't focus it.
        self.rescan_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        if one_line:
            self._lay_out_one_line()
        else:
            self._lay_out_two_lines()
        # A pick in the other place (Audio panel or record screen) shows here.
        self._own_change = False
        app_state.audio_devices_changed.connect(self._on_devices_changed)

    def _toggle_and_rescan(self):
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.extras_toggle)
        row.addSpacing(16)
        row.addWidget(self.rescan_btn)
        return row

    def _lay_out_two_lines(self):
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.addRow("Microphone", self.mic_combo)
        row = self._toggle_and_rescan()
        row.addStretch()
        form.addRow(row)
        form.addRow(self.extras)

    def _lay_out_one_line(self):
        """A grid, so rows a host adds (``add_row``) line up under Microphone."""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(6)
        self._grid.addWidget(QLabel("Microphone"), 0, 0)
        self._grid.addWidget(self.mic_combo, 0, 1)
        row = self._toggle_and_rescan()
        row.insertSpacing(0, 16)
        self._grid.addLayout(row, 0, 2)
        self._grid.setColumnStretch(3, 1)
        root.addLayout(self._grid)
        root.addWidget(self.extras, 0, Qt.AlignmentFlag.AlignLeft)

    def add_row(self, label, field, trailing=None):
        """Another row in the one-line layout: ``field`` takes the combo's
        width, ``trailing`` sits where the toggle does."""
        r = self._grid.rowCount()
        self._grid.addWidget(components.dim_label(label), r, 0)
        self._grid.addWidget(field, r, 1)
        if trailing is not None:
            self._grid.addWidget(trailing, r, 2)

    def _on_devices_changed(self):
        if self.isVisible() and not self._own_change:
            self.populate(self.extras.maximumHeight())

    def _saved(self):
        self._own_change = True
        try:
            self.app_state.audio_devices_changed.emit()
        finally:
            self._own_change = False

    def populate(self, max_list_height=None):
        mics = audio_devices.devices("max_input_channels")
        _fill(self.mic_combo, mics, audio_devices.input_index)
        self._fill_extras(mics, max_list_height)
        # Rescan takes PortAudio down and back up: undefined with a mic open.
        for w in (self.mic_combo, self.extras, self.rescan_btn):
            w.setEnabled(not audio_devices.mics_locked)
        self._sync_extras_toggle()

    def _rescan(self):
        """Blocks the UI ~340 ms on Windows, so repaint the button first."""
        self.rescan_btn.setText(" Rescanning...")
        self.rescan_btn.setEnabled(False)
        self.rescan_btn.repaint()
        self.app_state.audio_rescan_starting.emit()
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.BusyCursor))
        try:
            audio_devices.rescan()
        finally:
            QApplication.restoreOverrideCursor()
            self.rescan_btn.setText(" Rescan devices")
        self.populate()
        self.resized.emit()
        self.rescanned.emit()
        self._saved()
        self.rescan_btn.setFocus()

    def _on_extras_toggled(self, shown):
        self._sync_extras_toggle()
        self.resized.emit()

    def _sync_extras_toggle(self):
        count = len(audio_devices.extra_input_indices)
        text = (f"Additional microphones ({count})" if count
                else "Additional microphones")
        self.extras_toggle.setText(text)
        self.extras_toggle.setAccessibleName(text)

    def _fill_extras(self, mics, max_height=None):
        self.extras.blockSignals(True)
        self.extras.clear()
        for i, name in mics:
            if i == audio_devices.input_index:
                continue
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, i)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked
                               if i in audio_devices.extra_input_indices
                               else Qt.CheckState.Unchecked)
            self.extras.addItem(item)
        self.extras.blockSignals(False)
        # So tabbing in shows a row and Space has something to tick.
        if self.extras.count():
            self.extras.setCurrentRow(0)
        # Tall and wide enough for every row: scrolls only past the screen,
        # or past max_rows.
        shown = self.extras.count()
        if self._max_rows:
            shown = min(shown, self._max_rows)
        rows = sum(self.extras.sizeHintForRow(r) for r in range(shown))
        height = rows + 2 * self.extras.frameWidth() + 4
        if max_height:
            height = min(height, max_height)
        self.extras.setFixedHeight(height)
        self.extras.setMinimumWidth(self.extras.sizeHintForColumn(0)
                                    + 2 * self.extras.frameWidth() + 24)

    def _on_mic(self, _index):
        device = self.mic_combo.currentData()
        if device is None:
            return
        audio_devices.set_input(device)
        # The new main mic leaves the list below; the old one joins it.
        self._fill_extras(audio_devices.devices("max_input_channels"),
                          self.extras.height())
        self._sync_extras_toggle()
        self.resized.emit()
        self._saved()

    def _on_row_clicked(self, item):
        # A press on the box itself emits no itemPressed and toggles on its
        # own, so only a press this click recorded counts.
        pressed, self._pressed_state = self._pressed_state, None
        if pressed is not None and item.checkState() == pressed:
            item.setCheckState(Qt.CheckState.Unchecked
                               if pressed == Qt.CheckState.Checked
                               else Qt.CheckState.Checked)

    def _on_extras(self, _item):
        chosen = [self.extras.item(r).data(Qt.ItemDataRole.UserRole)
                  for r in range(self.extras.count())
                  if self.extras.item(r).checkState() == Qt.CheckState.Checked]
        audio_devices.set_extras(chosen)
        self._sync_extras_toggle()
        self._saved()


class AudioPanel(QFrame):
    """The dropdown. A Popup window: a click outside or Esc closes it."""

    def __init__(self, app_state, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.app_state = app_state
        self.setObjectName("audioPanel")
        self.setStyleSheet(components.card_style("audioPanel", "panel",
                                                 children="QLabel"))
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        sections = QHBoxLayout()
        sections.setSpacing(32)
        recording, form = self._section("Recording")
        self.mics = MicPicker(app_state)
        self.mics.resized.connect(lambda: self.isVisible() and self._place())
        self.mics.rescanned.connect(self._on_rescanned)
        form.addRow(self.mics)
        self.lock_note = QLabel("Locked for this recording session.\n"
                                "Finish it to change microphones.")
        self.lock_note.setStyleSheet(f"color: {theme.colors()['text_dim']};")
        form.addRow("", self.lock_note)
        sections.addLayout(recording)

        playback, form = self._section("Playback")
        self.out_combo = _combo("Playback device")
        self.out_combo.currentIndexChanged.connect(self._on_output)
        form.addRow("Output", self.out_combo)
        sections.addLayout(playback)
        root.addLayout(sections)

    @staticmethod
    def _section(title):
        """(column, form): a heading over a form. Later settings are rows."""
        column = QVBoxLayout()
        column.setSpacing(8)
        heading = QLabel(title)
        heading.setStyleSheet(f"color: {theme.colors()['text_dim']}; "
                              f"font-weight: 600;")
        column.addWidget(heading)
        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        column.addLayout(form)
        column.addStretch()
        return column, form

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

    def open_below(self, button):
        self._populate(max_list_height=self._max_list_height())
        self._place()
        self.show()
        (self.out_combo if audio_devices.mics_locked
         else self.mics.mic_combo).setFocus()

    def _max_list_height(self):
        return self.parentWidget().screen().availableGeometry().height() - 220

    def _place(self):
        """Fit to content, right-aligned under the button, on screen."""
        button = self.parentWidget()
        screen = button.screen().availableGeometry()
        # adjustSize alone keeps the old height after the list hides.
        self.layout().activate()
        self.resize(self.sizeHint())
        corner = button.mapToGlobal(QPoint(button.width(), button.height()))
        x = max(screen.left(), corner.x() - self.width())
        y = min(corner.y() + 2, screen.bottom() - self.height())
        self.move(x, y)

    def _populate(self, max_list_height=None):
        locked = audio_devices.mics_locked
        self.mics.populate(max_list_height)
        _fill(self.out_combo, audio_devices.devices("max_output_channels"),
              audio_devices.output_index)
        self.lock_note.setVisible(locked)

    def _on_output(self, _index):
        device = self.out_combo.currentData()
        if device is None:
            return
        audio_devices.set_output(device)
        self.app_state.audio_devices_changed.emit()

    def _on_rescanned(self):
        self._populate(max_list_height=self._max_list_height())
        self._place()
        self.mics.rescan_btn.setFocus()



class AudioMenu(QToolButton):

    def __init__(self, app_state, parent=None):
        super().__init__(parent)
        # Leading space: Qt's icon-to-text gap is fixed and tight.
        self.setText(" Audio")
        # Set on the button: the toolbar's style only reaches buttons it
        # builds for actions, not one handed to addWidget.
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName("Audio devices")
        self.panel = AudioPanel(app_state, self)
        self.clicked.connect(lambda: self.panel.open_below(self))
        app_state.audio_devices_changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.setIcon(icons.speaker())
        primary, extras = audio_devices.recording_mics()
        mics = [audio_devices.input_name(i) for i in (primary, *extras)]
        lines = ["Microphone: " + mics[0]]
        lines += ["Additional: " + name for name in mics[1:]]
        lines.append("Playback: " + audio_devices.output_name())
        if audio_devices.mics_locked:
            lines.append("Microphones locked until this recording session is finished")
        self.setToolTip("\n".join(lines))
