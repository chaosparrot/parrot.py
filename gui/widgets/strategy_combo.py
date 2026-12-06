"""The detection strategy, by the name the code uses.

Items are the segmenter's own strategy strings
(``auto_dBFS_secondary_dBFS_reject_cont_45ms_repair``), the same text config and
the take's ``_metadata.json`` hold, so what is on screen can be looked up in
``lib/stream_processing.py``. Each preset's description is its tooltip.
"""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox

from gui.services import strategies


def default_strategy():
    """The Settings default, as config holds it: new takes record with this."""
    return strategies.CURRENT_DETECTION_STRATEGY


class StrategyCombo(QComboBox):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName("Detection strategy")
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for _key, _label, strategy, description in strategies.PRESETS:
            self._add(strategy, description)
        self.currentIndexChanged.connect(self._sync_tooltip)
        self._sync_tooltip()

    def _add(self, strategy, description):
        self.addItem(strategy, strategy)
        self.setItemData(self.count() - 1, description,
                         Qt.ItemDataRole.ToolTipRole)

    def strategy(self):
        return self.currentData()

    def description(self):
        return self.itemData(self.currentIndex(), Qt.ItemDataRole.ToolTipRole) or ""

    def set_strategy(self, strategy):
        """Select ``strategy`` without emitting. One outside the presets (a take
        recorded under an older curation) is added rather than misreported."""
        strategy = strategy or default_strategy()
        index = self.findData(strategy)
        self.blockSignals(True)
        if index < 0:
            self._add(strategy, "Not one of the current presets.")
            index = self.count() - 1
        self.setCurrentIndex(index)
        self.blockSignals(False)
        self._sync_tooltip()

    def _sync_tooltip(self, *_):
        self.setToolTip(self.description())
