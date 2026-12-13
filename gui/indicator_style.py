"""Draws the box of every check box and the circle of every radio button in the
app, in the theme's colours. Qt's own Fusion look drew them too dark to see on
our background. Installed once, in app.py.

Not done in the stylesheet: styling `::indicator` loses the tick unless it's an
image file."""
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QProxyStyle, QStyle, QStyleFactory

from gui import theme

_PE = QStyle.PrimitiveElement
_SF = QStyle.StateFlag

# The tick, in fractions of the box
_TICK = ((0.24, 0.54), (0.43, 0.72), (0.76, 0.30))


def _square(rect):
    """Half-pixel aligned, so the 1px border stays crisp."""
    side = min(rect.width(), rect.height())
    return QRectF(rect.x() + (rect.width() - side) / 2.0 + 0.5,
                  rect.y() + (rect.height() - side) / 2.0 + 0.5,
                  side - 1, side - 1)


def _colors(state):
    t = theme.colors()
    if not state & _SF.State_Enabled:
        return (QColor(t["disabled_bg"]), QColor(t["border"]),
                QColor(t["disabled_text"]))
    if state & _SF.State_On:
        return (QColor(t["accent"]), QColor(t["accent"]),
                QColor(t["accent_text"]))
    edge = t["text"] if state & _SF.State_MouseOver else t["control_border"]
    return QColor(t["base"]), QColor(edge), QColor(t["text"])


class IndicatorStyle(QProxyStyle):
    def drawPrimitive(self, element, option, painter, widget=None):
        if element == _PE.PE_IndicatorCheckBox:
            self._checkbox(option, painter)
        elif element == _PE.PE_IndicatorRadioButton:
            self._radio(option, painter)
        else:
            super().drawPrimitive(element, option, painter, widget)

    def _checkbox(self, option, painter):
        rect = _square(QRectF(option.rect))
        fill, edge, mark = _colors(option.state)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(fill)
        painter.setPen(QPen(edge, 1.4))
        painter.drawRoundedRect(rect, 3, 3)
        if option.state & _SF.State_On:
            path = QPainterPath()
            for i, (fx, fy) in enumerate(_TICK):
                point = (rect.x() + rect.width() * fx,
                         rect.y() + rect.height() * fy)
                path.moveTo(*point) if i == 0 else path.lineTo(*point)
            painter.setPen(QPen(mark, max(1.6, rect.width() * 0.13),
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                                Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        painter.restore()

    def _radio(self, option, painter):
        rect = _square(QRectF(option.rect))
        fill, edge, mark = _colors(option.state)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(fill)
        painter.setPen(QPen(edge, 1.4))
        painter.drawEllipse(rect)
        if option.state & _SF.State_On:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(mark)
            inset = rect.width() * 0.28
            painter.drawEllipse(rect.adjusted(inset, inset, -inset, -inset))
        painter.restore()


def install(app):
    """Fusion, with the indicators repainted. Replaces app.setStyle("Fusion")."""
    app.setStyle(IndicatorStyle(QStyleFactory.create("Fusion")))
