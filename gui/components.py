"""Shared UI primitives.

Imports nothing from ``pages/``, so anything may import it.
Colours and type sizes come from ``theme``.
"""
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import QLabel, QMenu, QPushButton, QVBoxLayout, QWidget

from gui import icons, theme


def heading_style(rank="card"):
    """One of the ranks in ``theme.TYPE_SCALE``."""
    t = theme.colors()
    size = theme.TYPE_SCALE[rank]
    return f"font-size: {size}px; font-weight: bold; color: {t['text_bright']};"


def primary_button_style():
    """Accent-filled call to action. One per screen."""
    t = theme.colors()
    return (f"QPushButton#primaryAction {{ background-color: {t['accent']}; "
            f"color: {t['accent_text']}; font-weight: bold; border: none; "
            f"border-radius: {t['radius']}; padding: 6px 18px; }} "
            # Else the app-wide QPushButton:hover greys it out.
            f"QPushButton#primaryAction:hover {{ "
            f"background-color: {t['accent']}; }} "
            f"QPushButton#primaryAction:focus {{ "
            f"border: 2px solid {t['focus']}; padding: 4px 16px; }} "
            f"QPushButton#primaryAction:disabled {{ "
            f"background-color: {t['disabled_bg']}; "
            f"color: {t['disabled_text']}; }}")


def ghost_button_style():
    """Borderless and dim, for a quiet secondary action."""
    t = theme.colors()
    return (f"QPushButton#secondaryAction {{ color: {t['text_dim']}; "
            f"border: none; background: transparent; padding: 3px 8px; }} "
            f"QPushButton#secondaryAction:hover {{ color: {t['text_bright']}; }} "
            f"QPushButton#secondaryAction:focus {{ "
            f"border: 2px solid {t['focus']}; padding: 1px 6px; }}")


class EmptyState(QWidget):
    """Centered title and body, for a view with nothing to show."""

    # Measured line length for the body copy. Wider reads as a paragraph.
    BODY_WIDTH = 460

    def __init__(self, title, body=""):
        super().__init__()
        t = theme.colors()
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 24, 24, 24)
        v.setSpacing(8)

        self.title = QLabel(title)
        self.title.setStyleSheet(heading_style("section"))
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.title)

        self.body = QLabel(body)
        self.body.setWordWrap(True)
        self.body.setStyleSheet(f"color: {t['text_dim']};")
        self.body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.body.setFixedWidth(self.BODY_WIDTH)
        # A word-wrapped label reports a one-line sizeHint, so the layout
        # clips it unless told the height
        self.body.setMinimumHeight(max(0, self.body.heightForWidth(self.BODY_WIDTH)))
        self.body.setVisible(bool(body))
        v.addWidget(self.body, 0, Qt.AlignmentFlag.AlignHCenter)


def center_in(layout, panel):
    """Center `panel` vertically in an otherwise empty container: springs above
    and below, ahead of the container's own trailing stretch."""
    layout.insertStretch(layout.count() - 1)
    layout.insertWidget(layout.count() - 1, panel, 0,
                        Qt.AlignmentFlag.AlignHCenter)


def more_button(tooltip, accessible_name, fill, beside=None):
    """setMenu, not exec() at a point: otherwise clicking the button again
    reopens the menu instead of closing it."""
    btn = QPushButton()
    btn.setObjectName("moreButton")
    btn.setIcon(icons.dots())
    btn.setIconSize(QSize(13, 13))
    btn.setToolTip(tooltip)
    btn.setAccessibleName(accessible_name)
    btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    btn.setFixedWidth(40)
    btn.setStyleSheet(more_button_style())
    reference = beside if beside is not None else QPushButton("Ag")
    reference.ensurePolished()
    btn.setFixedHeight(reference.sizeHint().height())
    menu = QMenu(btn)
    menu.aboutToShow.connect(lambda: (menu.clear(), fill(menu)))
    btn.setMenu(menu)
    return btn


def more_button_style():
    t = theme.colors()
    return (f"QPushButton#moreButton {{ background: transparent; "
            f"border: 1px solid transparent; border-radius: {t['radius']}; "
            f"padding: 6px 8px; }} "
            f"QPushButton#moreButton:hover {{ background: {t['button_hover']}; }} "
            f"QPushButton#moreButton:pressed, QPushButton#moreButton:open {{ "
            f"background: {t['button']}; }} "
            f"QPushButton#moreButton:focus {{ border: 2px solid {t['focus']}; "
            f"padding: 5px 7px; }} "
            f"QPushButton#moreButton::menu-indicator {{ image: none; width: 0px; }}")
