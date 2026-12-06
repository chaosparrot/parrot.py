"""Settings page.

Edits the user-overridable config (persisted to data/code/config.py), the same
file the CLI reads. Most values are read by the engine at import time, so
changes apply on the next launch - the page states this rather than pretending
they're live.

Only what new recordings start with. A recording keeps the strategy and
threshold mode it was recorded with, so nothing here changes one already made.
"""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QComboBox,
    QPushButton, QScrollArea, QFrame
)

from config.config import THRESHOLD_DETECTION
from gui import components, content, theme
from gui.services import user_config
from gui.widgets.strategy_combo import StrategyCombo, default_strategy

# Home's content column, so the two page titles land in the same place when you
# switch tabs (within the width of a scrollbar, which only one of them has).
CONTENT_WIDTH = 980


class SettingsPage(QWidget):
    def __init__(self, app_state, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self._setup_ui()

    def _section(self, title, layout_cls=QVBoxLayout):
        """A card with its title above it. Registers the restyle closure so a
        theme switch repaints it."""
        wrapper, layout, restyle = components.section_card(
            title, layout_cls=layout_cls)
        self._section_restyles.append(restyle)
        if isinstance(layout, QFormLayout):
            # Left, not Qt's centred-and-right-aligned default: a row whose
            # label is pushed away from its control is hard to read across.
            layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft
                                     | Qt.AlignmentFlag.AlignVCenter)
            layout.setFormAlignment(Qt.AlignmentFlag.AlignLeft
                                    | Qt.AlignmentFlag.AlignTop)
            # Combos keep their natural width - one stretched the full row
            # reads as a text field waiting to be filled in.
            layout.setFieldGrowthPolicy(
                QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
            layout.setHorizontalSpacing(14)
        return wrapper, layout

    def _describe(self, form, text):
        """Help text under a row. Spans both columns - in the field column it
        wraps to the width of the widest combo and leaves the card half empty."""
        label = QLabel(text)
        label.setWordWrap(True)
        label.setContentsMargins(0, 0, 0, 4)
        self._dim_labels.append(label)
        form.addRow(label)
        return label

    def _setup_ui(self):
        self._dim_labels = []
        self._section_restyles = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Tab goes to the controls, not the scroll area.
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        outer.addWidget(scroll)

        body = QWidget()
        # Capped and centred: a card stretched to a 1600px window puts its label
        # at one end of the row and its control at the other.
        centre = QHBoxLayout(body)
        centre.setContentsMargins(32, 28, 32, 28)
        column = QWidget()
        column.setMaximumWidth(CONTENT_WIDTH)
        centre.addStretch(1)
        centre.addWidget(column, 1000)
        centre.addStretch(1)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        scroll.setWidget(body)

        self.title_label = QLabel("Settings")
        layout.addWidget(self.title_label)

        self.note = QLabel(
            f"Changes are saved to {user_config.USER_CONFIG_PATH} "
            "and take effect the next time you launch Parrot.py.")
        self.note.setWordWrap(True)
        self._dim_labels.append(self.note)
        layout.addWidget(self.note)

        section, form = self._section("Detection for new recordings", QFormLayout)

        self.threshold_combo = QComboBox()
        self.threshold_combo.addItem("Strict - rapid back-to-back sounds", "strict")
        self.threshold_combo.addItem("Lenient - more space between sounds", "lenient")
        idx = self.threshold_combo.findData(THRESHOLD_DETECTION)
        if idx >= 0:
            self.threshold_combo.setCurrentIndex(idx)
        form.addRow("Threshold mode:", self.threshold_combo)

        self._describe(form, content.short("detection"))

        # The same list, by the same names, as the Detection panel after a take.
        self.strategy_combo = StrategyCombo()
        self.strategy_combo.set_strategy(default_strategy())
        self.strategy_combo.currentIndexChanged.connect(self._on_strategy_changed)
        form.addRow("Default strategy:", self.strategy_combo)

        self.strategy_desc = self._describe(form, self.strategy_combo.description())

        layout.addWidget(section)

        save_row = QHBoxLayout()
        save_row.addStretch()
        self.status_label = QLabel("")
        save_row.addWidget(self.status_label)
        save_btn = QPushButton("Save settings")
        save_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        save_btn.clicked.connect(self._on_save)
        save_row.addWidget(save_btn)
        layout.addLayout(save_row)

        layout.addStretch()
        self._apply_theme_styles()

    def _apply_theme_styles(self):
        t = theme.colors()
        self.title_label.setStyleSheet(components.heading_style("title"))
        for label in self._dim_labels:
            label.setStyleSheet(f"color: {t['text_dim']};")
        self.status_label.setStyleSheet(f"color: {t['accent']};")
        for restyle in self._section_restyles:
            restyle()

    def _on_strategy_changed(self, _index):
        self.strategy_desc.setText(self.strategy_combo.description())

    def _on_save(self):
        updates = {
            "THRESHOLD_DETECTION": self.threshold_combo.currentData(),
            "CURRENT_DETECTION_STRATEGY": self.strategy_combo.strategy(),
        }
        try:
            user_config.write_user_config(updates)
            self.status_label.setText("Saved - applies on next launch.")
        except Exception as exc:
            self.status_label.setText(f"Couldn't save: {exc}")

    def refresh_theme(self):
        self._apply_theme_styles()
