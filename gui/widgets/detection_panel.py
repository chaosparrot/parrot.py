"""Re-detect a saved clip at a threshold you choose.

Both screens that show a take need this. Sounds -> edit view is where you come
back to a recording weeks later; the recording view needs it the moment you hit
Pause, which is when you can still see what detection missed and record it
again. Before this was shared, the recording view had nothing and sent you to a
second screen, and the same idea had two vocabularies: an Automatic/Manual combo
in one place, a slider with Apply and Auto-detect in the other.

The lane is the same number as the slider, drawn on the audio. Dragging the line
moves the slider and re-detects on release; both write a ``.MANUAL.srt`` that
takes precedence over the automatic one.

What stays with the host: taking the clip busy while a pass runs, and what to do
with the srt that comes back.
"""
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QVBoxLayout
)

from gui import components
from gui.services import library_ops
from gui.widgets.click_slider import ClickSlider, slider_qss
from gui.widgets.strategy_combo import StrategyCombo
from gui.workers.segment_worker import (
    ReSegmentWorker, ResetWorker, has_manual_override, read_override
)


class DetectionPanel(QGroupBox):
    """Threshold and Apply on one line, strategy and type on the next. Drives
    the re-detection workers."""

    TITLE = "Detection"

    status = pyqtSignal(str)            # a line for the host's status/hint label
    busy_changed = pyqtSignal(bool, str)  # a pass started/finished, with a caption
    changed = pyqtSignal(str)           # a new srt was written
    finished = pyqtSignal(bool)         # a pass ended; True if it succeeded

    def __init__(self, history, parent=None):
        super().__init__(self.TITLE, parent)
        self.history = history
        self.wav_path = None
        self.label = None
        self.worker = None
        self.lane = None
        # Whether the host is already rewriting these files (a trim). Asked
        # before every pass, because the panel cannot see the host's work.
        self.host_busy = lambda: False
        # (min_dbfs, duration_type, strategy) of the last detect, to skip
        # redundant re-runs
        self._last_applied = None
        # The same three as they stand on disk. Apply goes green when the controls
        # leave it, so the accent means "there is something to apply" rather
        # than "this button exists".
        self._on_disk = None
        self._auto_settled = False

        # Retry an Apply that arrived while something else was writing.
        self._apply_timer = QTimer(self)
        self._apply_timer.setSingleShot(True)
        self._apply_timer.setInterval(350)
        self._apply_timer.timeout.connect(self.apply)

        self._setup_ui()

    # ---- ui ------------------------------------------------------------

    def _setup_ui(self):
        outer = QVBoxLayout(self)
        row = QHBoxLayout()
        outer.addLayout(row)
        row.addWidget(QLabel("Threshold:"))
        self.slider = ClickSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(-96, 0)
        self.slider.setValue(-40)
        self.slider.setMinimumWidth(220)
        self.slider.setMinimumHeight(24)
        self.slider.valueChanged.connect(self._on_slider)
        self.slider.setStyleSheet(slider_qss())
        row.addWidget(self.slider, 1)
        self.slider_label = QLabel("-40 dBFS")
        self.slider_label.setMinimumWidth(80)
        row.addWidget(self.slider_label)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.apply_btn.setToolTip("Re-detect with this threshold, strategy and type")
        self.apply_btn.clicked.connect(self.apply)
        row.addWidget(self.apply_btn)
        self.reset_btn = QPushButton("Auto-detect")
        self.reset_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.reset_btn.setToolTip("Let detection find the threshold automatically "
                                  "(drops the manual override); the slider then "
                                  "shows what it picked")
        self.reset_btn.clicked.connect(self.reset)
        row.addWidget(self.reset_btn)

        # Both decide which crossings of the line become blue, so both are in
        # view, and both wait for Apply like the threshold.
        rules_row = QHBoxLayout()
        outer.addLayout(rules_row)
        rules_row.addWidget(QLabel("Strategy:"))
        self.strategy_combo = StrategyCombo()
        self.strategy_combo.currentIndexChanged.connect(self._refresh_apply)
        rules_row.addWidget(self.strategy_combo)
        rules_row.addSpacing(16)
        rules_row.addWidget(QLabel("Type:"))
        self.duration_combo = QComboBox()
        self.duration_combo.addItem("Auto", "")
        self.duration_combo.addItem("Discrete", "discrete")
        self.duration_combo.addItem("Continuous", "continuous")
        self.duration_combo.setToolTip("Discrete: short hits like clicks. "
                                       "Continuous: held sounds like hisses.")
        self.duration_combo.currentIndexChanged.connect(self._refresh_apply)
        rules_row.addWidget(self.duration_combo)
        rules_row.addStretch()

    def attach_lane(self, lane):
        """Wire the clip's dBFS lane to the slider.

        Two grips on one control, not two flows. The line used to re-detect on
        release while the slider waited for Apply, so the same number committed
        differently depending on which end you grabbed. Now both only move the
        value and light Apply.

        The line pushes into the slider, never the reverse: one of them has to
        be the source of truth.
        """
        self.lane = lane
        lane.threshold_moved.connect(self._on_lane_moved)

    def refresh_theme(self):
        self.slider.setStyleSheet(slider_qss())
        components.refresh_primary(self.apply_btn)

    # ---- binding a clip -------------------------------------------------

    def bind(self, wav_path, label, threshold=None):
        """Point at a clip.

        ``threshold`` is for a take that was just recorded against a threshold
        someone pinned live: the srt on disk came from that value, but no
        ``.MANUAL.srt`` exists yet, so disk alone would report it as automatic.
        """
        self.wav_path = wav_path
        self.label = label
        self._apply_timer.stop()
        self._last_applied = None
        if threshold is None:
            self.sync_from_file()
        else:
            self.strategy_combo.set_strategy(library_ops.take_strategy(wav_path))
            self._set_slider(threshold)
            self._set_type("")
            self._show_on_lane("manual")
            # Arriving is not changing. The accent waits for the first move.
            self._settle()
        self.set_busy(False)

    def clear(self):
        self.wav_path = None
        self.label = None
        self._apply_timer.stop()
        self._last_applied = None
        self._on_disk = None
        self._refresh_apply()

    def resync(self):
        """The files moved under us - an undo, a redo, a trim.

        Re-read them, and let the next Apply run even if it repeats the last
        value: what was applied and what is on disk have just come apart, so
        "no change to apply" would refuse a pass that would change everything.
        """
        if not self.wav_path:
            return
        self._last_applied = None
        self.sync_from_file()

    def sync_from_file(self):
        """Move the slider to whatever threshold is on disk - so after
        Auto-detect it shows the value detection picked.

        The lane follows, and says which of the two it is: a value someone set,
        or the floor detection settled on for a threshold that moves per sound.
        """
        existing, duration_type = read_override(self.wav_path)
        manual = has_manual_override(self.wav_path)
        # An undo can restore the sidecar too.
        self.strategy_combo.set_strategy(library_ops.take_strategy(self.wav_path))
        self._set_slider(existing if existing is not None else -40)
        # Automatic writes a duration_type too, with what it found. Only a
        # manual override makes it a value someone chose; otherwise it is
        # what Auto is detecting as, shown on the Auto item.
        if manual:
            self._set_type(duration_type)
        else:
            self._set_type("", detected=duration_type)
        # A settled 0 means calibration never engaged: it needs ten onset
        # valleys. A line at 0 would claim a cutoff nothing can clear.
        self._auto_settled = existing is not None and existing < 0
        self._show_on_lane("manual" if manual else "auto",
                           visible=manual or self._auto_settled)
        self._settle()

    def _current_params(self):
        return (self.slider.value(), self.duration_combo.currentData(),
                self.strategy_combo.strategy())

    def _settle(self):
        """The controls now match disk. Nothing to apply until one of them moves."""
        self._on_disk = self._current_params()
        self._refresh_apply()

    def has_pending(self):
        """A threshold, type or strategy the controls show and the files do not.

        Measured against what was last read off disk, not against the last
        Apply: an undo moves disk under us without touching either control.
        """
        return (bool(self.wav_path) and self._on_disk is not None
                and self._current_params() != self._on_disk)

    def pending_summary(self):
        """The unapplied change, named, for a host asking about it on the way out."""
        bits = []
        if not self._only_strategy_changed():
            bits.append(f"{self.slider.value()} dBFS")
            if self.duration_combo.currentData():
                bits.append(self.duration_combo.currentText().lower())
        if self._on_disk and self.strategy_combo.strategy() != self._on_disk[2]:
            bits.append(self.strategy_combo.strategy())
        return " / ".join(bits)

    def _refresh_apply(self, *_):
        """Green means there is something to apply."""
        components.set_primary(self.apply_btn, self.has_pending())

    def _set_slider(self, value):
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(value)))
        self.slider.blockSignals(False)
        self.slider_label.setText(f"{self.slider.value()} dBFS")

    def _set_type(self, duration_type, detected=None):
        """``detected`` is what automatic detection found, named on the Auto
        item: "Auto (continuous)". Picking it still means "let detection
        decide", which may come out different after the next Apply."""
        index = self.duration_combo.findData(duration_type or "")
        self.duration_combo.blockSignals(True)
        self.duration_combo.setItemText(0, f"Auto ({detected})" if detected else "Auto")
        self.duration_combo.setCurrentIndex(max(0, index))
        self.duration_combo.blockSignals(False)

    def _show_on_lane(self, mode, visible=True):
        if self.lane is None:
            return
        self.lane.set_threshold(self.slider.value())
        self.lane.set_mode(mode)
        self.lane.set_editable(True)
        self.lane.set_line_visible(visible)

    def _on_slider(self, *_):
        self.slider_label.setText(f"{self.slider.value()} dBFS")
        self._refresh_apply()
        # Touching the slider is choosing, so the lane stops reporting what
        # detection found and starts showing what is about to be applied.
        self._show_on_lane("manual")

    def _on_lane_moved(self, value):
        """Dragging the line moves the slider, not the other way round."""
        self.slider.setValue(int(round(value)))

    # ---- running a pass -------------------------------------------------

    def is_busy(self):
        return self.worker is not None

    def set_busy(self, busy):
        for w in (self.apply_btn, self.reset_btn, self.slider,
                  self.duration_combo, self.strategy_combo):
            w.setEnabled(not busy)

    def _finish_worker(self):
        """Tear a finished detection thread down safely. The result signal fires
        before run() returns, so wait() before dropping the reference or a
        still-running QThread gets deleted (a hard crash)."""
        w = self.worker
        self.worker = None
        if w is not None:
            w.wait()
            w.deleteLater()

    def _start(self, worker, caption, message):
        self.history.checkpoint()
        self.worker = worker
        self.set_busy(True)
        self.busy_changed.emit(True, caption)
        self.status.emit(message)
        worker.finished_ok.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.start()

    def apply(self):
        """Starts a pass, or says why not. A refusal ends as a failed pass
        would, so a host waiting to leave on one stays instead."""
        if not self.wav_path:
            self.finished.emit(False)
            return
        if self.worker or self.host_busy():
            # Something is still writing; retry once it's free so the latest
            # threshold the user landed on is the one that sticks.
            self._apply_timer.start()
            return
        params = self._current_params()
        if params == self._last_applied:
            self.status.emit("No change to apply.")
            self.finished.emit(False)
            return  # nothing changed since the last detect - skip the slow work
        if (self._on_disk and params[0] == self._on_disk[0]
                and not self._auto_settled and not self._only_strategy_changed()
                and not has_manual_override(self.wav_path)):
            # A Type change pins the slider too, and it is not a threshold
            # detection found, just where the slider was parked.
            self.status.emit("Set a threshold first: detection hasn't settled on one for this take.")
            self.finished.emit(False)
            return
        self._last_applied = params
        min_dbfs, duration_type, strategy = params
        if self._only_strategy_changed():
            # The slider is showing where auto settled. Applying it would pin
            # that value as manual, which nobody asked for.
            worker = ResetWorker(self.wav_path, self.label, strategy)
        else:
            worker = ReSegmentWorker(self.wav_path, self.label, min_dbfs,
                                     duration_type, strategy)
        self._start(worker, "Re-detecting…", "Re-detecting…")

    def _only_strategy_changed(self):
        """An automatic take where only the strategy moved."""
        return (self._on_disk is not None
                and self._current_params()[:2] == self._on_disk[:2]
                and not has_manual_override(self.wav_path))

    def reset(self):
        if self.worker or self.host_busy() or not self.wav_path:
            return
        self._apply_timer.stop()
        self._last_applied = None   # auto state - let the next threshold apply
        self._start(ResetWorker(self.wav_path, self.label,
                                self.strategy_combo.strategy()),
                    "Auto-detecting…", "Resetting to automatic detection…")

    def _on_done(self, srt_path):
        self._finish_worker()
        self.sync_from_file()
        self.set_busy(False)
        self.busy_changed.emit(False, "")
        self.changed.emit(srt_path)
        self.status.emit("Detection updated.")
        # Last, so a host that leaves the screen on this does it with every
        # other slot already run.
        self.finished.emit(True)

    def _on_failed(self, message, wrote_files):
        self._finish_worker()
        self._last_applied = None   # let the user retry the same threshold
        if wrote_files:
            # Part of the take was rewritten before it died. Keep the checkpoint
            # so Ctrl+Z still reaches a change that happened, and re-read what
            # is actually on disk now.
            self.sync_from_file()
            self.changed.emit("")   # "" = whatever the host resolves for itself
        else:
            self.history.discard_last_checkpoint()
        self.set_busy(False)
        self.busy_changed.emit(False, "")
        self.status.emit("")
        QMessageBox.warning(self, "Couldn't update detection", message)
        self.finished.emit(False)

    def cleanup(self):
        self._apply_timer.stop()
        if self.worker is not None:
            self.worker.wait()
            self.worker = None
