"""View options: how the audio on screen is shown, on the right of the row above it.

The controls read their state from the page; ``sync()`` after a key changes
one.
"""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QRadioButton

from gui import theme


def _always():
    return True


class ViewOptions(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("viewOptions")
        self._synced = []      # refresh callables, one per control
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        t = theme.colors()
        self.setStyleSheet(
            f"QFrame#viewOptions {{ border: none; background: transparent; }} "
            f"QFrame#viewOptions QCheckBox, QFrame#viewOptions QRadioButton {{ "
            f"background: transparent; color: {t['text']}; spacing: 6px; "
            f"border: 2px solid transparent; border-radius: {t['radius']}; padding: 2px 4px; }} "
            f"QFrame#viewOptions QCheckBox:focus, QFrame#viewOptions QRadioButton:focus {{ "
            f"border-color: {t['focus']}; }} "
            f"QFrame#viewOptions QCheckBox:disabled, QFrame#viewOptions QRadioButton:disabled {{ "
            f"color: {t['disabled_text']}; }}")

    def add_choice(self, options, current, pick):
        """One of several, e.g. waveform or spectrogram. ``options`` are
        (text, key, value); ``current()`` returns the value shown now."""
        for text, key, value in options:
            btn = self._add(QRadioButton(text), text, key)
            btn.clicked.connect(lambda _c=False, v=value: self._run(pick, v))
            self._synced.append(lambda b=btn, v=value: b.setChecked(current() == v))
        self.sync()

    def add_toggle(self, text, key, checked, toggle, enabled=_always):
        btn = self._add(QCheckBox(text), text, key)
        btn.clicked.connect(lambda: self._run(toggle))
        self._synced.append(lambda b=btn: (
            b.setChecked(bool(checked())), b.setEnabled(enabled())))
        self.sync()

    def sync(self):
        for refresh in self._synced:
            refresh()

    def _add(self, btn, text, key):
        btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        btn.setAccessibleName(text)
        btn.setToolTip(f"{text} - {key}")
        self._layout.addWidget(btn)
        return btn

    def _run(self, slot, *args):
        slot(*args)
        self.sync()
