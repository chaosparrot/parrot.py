"""View bar: how the audio on screen is shown, on the right of the toolbar
above it. Same place on every screen with audio, so it can grow by one option
at a time.

Radio buttons and checkboxes, not toggle buttons: beside the tools they say
"this is a setting" where a button says "this does something now".

The controls read their state from the screen; ``sync()`` after a key changes
one.
"""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QRadioButton

from gui import theme


def _always():
    return True


class ViewBar(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("viewBar")
        self._synced = []      # refresh callables, one per control
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(14)
        self.refresh_theme()

    def add_choice(self, options, current, pick, enabled=_always, shown=_always):
        """One of several, e.g. waveform or spectrogram. ``options`` are
        (text, key, value); ``current()`` returns the value shown now.
        ``shown`` hides an option where it cannot apply at all, rather than
        greying it: the live view has no spectrogram to switch to."""
        for text, key, value in options:
            btn = self._add(QRadioButton(text), text, key)
            btn.clicked.connect(lambda _c=False, v=value: self._run(pick, v))
            self._synced.append(lambda b=btn, v=value: (
                b.setChecked(current() == v), b.setEnabled(enabled()),
                b.setVisible(shown())))
        self.sync()

    def add_toggle(self, text, key, checked, toggle, enabled=_always, short=None,
                   shown=_always):
        """``short`` labels it when ``text`` is too long for the bar; the full
        text stays its accessible name and tooltip."""
        btn = self._add(QCheckBox(short or text), text, key)
        btn.clicked.connect(lambda: self._run(toggle))
        self._synced.append(lambda b=btn: (
            b.setChecked(bool(checked())), b.setEnabled(enabled()),
            b.setVisible(shown())))
        self.sync()

    def sync(self):
        for refresh in self._synced:
            refresh()

    def _add(self, btn, text, key):
        btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        btn.setAccessibleName(text)
        btn.setToolTip(f"{text} - {key}" if key else text)
        self._layout.addWidget(btn)
        return btn

    def _run(self, slot, *args):
        slot(*args)
        self.sync()

    def refresh_theme(self):
        t = theme.colors()
        self.setStyleSheet(
            f"QFrame#viewBar {{ border: none; background: transparent; }} "
            f"QFrame#viewBar QCheckBox, QFrame#viewBar QRadioButton {{ "
            f"background: transparent; color: {t['text']}; spacing: 6px; }}")
