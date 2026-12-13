"""Delete confirmation in two steps: type the name, or tick a box."""
import html

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QCheckBox,
    QPushButton, QFrame
)

from gui import components, theme


def confirm_destructive(parent, *, title, body, detail=None,
                        confirm_text=None, confirm_label="Delete"):
    dialog = _ConfirmDialog(parent, title, body, detail, confirm_text,
                            confirm_label)
    return dialog.exec() == QDialog.DialogCode.Accepted


class _ConfirmDialog(QDialog):
    def __init__(self, parent, title, body, detail, confirm_text, confirm_label):
        super().__init__(parent)
        self._confirm_text = confirm_text
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(420)
        t = theme.colors()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        heading = QLabel(title)
        heading.setWordWrap(True)
        heading.setStyleSheet(components.heading_style("section"))
        layout.addWidget(heading)

        body_label = QLabel(body)
        body_label.setWordWrap(True)
        body_label.setStyleSheet(f"color: {t['text']};")
        layout.addWidget(body_label)

        if detail:
            detail_label = QLabel(detail)
            detail_label.setWordWrap(True)
            detail_label.setStyleSheet(
                f"color: {t['text_dim']}; ")
            frame = QFrame()
            frame.setObjectName("detailFrame")
            frame.setStyleSheet(
                f"QFrame#detailFrame {{ background-color: {t['base']}; border: 1px solid "
                f"{t['border']}; border-radius: {t['radius']}; }}")
            frame_layout = QVBoxLayout(frame)
            frame_layout.setContentsMargins(10, 8, 10, 8)
            frame_layout.addWidget(detail_label)
            layout.addWidget(frame)

        warn = QLabel("This can't be undone.")
        warn.setStyleSheet("color: #ef6b6b; font-weight: bold;")   # 4.99 on window
        layout.addWidget(warn)

        if confirm_text:
            prompt = QLabel(f"Type <b>{html.escape(confirm_text)}</b> to confirm:")
            prompt.setStyleSheet(f"color: {t['text_dim']};")
            layout.addWidget(prompt)
            self._field = QLineEdit()
            self._field.setPlaceholderText(confirm_text)
            self._field.setAccessibleName(f"Type {confirm_text} to confirm")
            self._field.textChanged.connect(self._revalidate)
            layout.addWidget(self._field)
            self._checkbox = None
        else:
            self._field = None
            self._checkbox = QCheckBox("I understand this is permanent.")
            self._checkbox.toggled.connect(self._revalidate)
            layout.addWidget(self._checkbox)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)

        self._confirm_btn = QPushButton(confirm_label)
        self._confirm_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._confirm_btn.setEnabled(False)
        self._confirm_btn.setDefault(True)
        self._confirm_btn.setStyleSheet(
            "QPushButton { background-color: #b03636; border: 1px solid #d14b4b;"
            " color: #ffffff; font-weight: bold; }"
            " QPushButton:hover { background-color: #c44141; }"
            f" QPushButton:focus {{ border: 2px solid {t['focus']}; }}"
            # The button you are asked to unlock must be readable while still
            # locked: #ab9494 measures 4.42 on this fill and still reads as off.
            " QPushButton:disabled { background-color: #4c2a2a; color: #ab9494;"
            " border-color: #5e3636; }")
        self._confirm_btn.clicked.connect(self.accept)
        buttons.addWidget(self._confirm_btn)
        layout.addLayout(buttons)

    def _revalidate(self, *_):
        if self._confirm_text is not None:
            ok = self._field.text().strip() == self._confirm_text.strip()
        else:
            ok = self._checkbox.isChecked()
        self._confirm_btn.setEnabled(ok)
