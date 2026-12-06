"""A horizontal level bar, on the levels lane's scale (FLOOR_DBFS to 0)."""
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from gui import theme
from gui.services.levels import FLOOR_DBFS

# determine_dBFS reads 6 dB high, so 0 is already loud and above it is close
# to clipping (memory: dbfs-reads-six-db-high).
HOT_DBFS = 0.0


class LevelMeter(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._level = None
        self.setMinimumWidth(240)
        self.setFixedHeight(12)

    def set_level(self, dbfs):
        self._level = dbfs
        self.update()

    def paintEvent(self, _event):
        t = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(t["border"]), 1))
        p.setBrush(QColor(t["plot_bg"]))
        p.drawRoundedRect(rect, 4, 4)
        if self._level is None:
            return
        level = max(FLOOR_DBFS, min(self._level, 0.0))
        fraction = (level - FLOOR_DBFS) / -FLOOR_DBFS
        fill = rect.adjusted(1, 1, -1, -1)
        fill.setWidth(fill.width() * fraction)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(t["warn"]) if self._level >= HOT_DBFS else QColor(*t["wave"]))
        p.drawRoundedRect(fill, 3, 3)
