"""A clip's audio graph plus every control that acts on it.

The recording view and the edit view do the same things to a saved wav - play
it, zoom it, select part of it, delete that part, undo - and used to do them
with two near-identical copies of the same ~130 lines. Both embed one of these
instead, so a fix lands in both and the keyboard and the buttons can never
disagree about what a key does.

What stays with the host: how a clip is found (``srt_provider``), what the words
for it are (``noun``), its own buttons, and which shortcuts are live in which
state - the recording view answers Space differently while it is recording.
"""
from PyQt6.QtCore import Qt, QTimer, QElapsedTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QMessageBox
)

from gui import components, icons
from gui.services import levels, playback
from gui.widgets.audio_graph import (
    AudioGraph, GRAPH_DISPLAY_SPECTROGRAM, GRAPH_DISPLAY_WAVEFORM, view_after_cut)
from gui.widgets.level_lane import LaneSplitter, LevelLane
from gui.workers.segment_worker import TrimWorker


class ClipEditorWidget(QWidget):
    """Preview + controls for one saved wav. ``open`` binds a clip."""

    status = pyqtSignal(str)            # a line for the host's status/hint label
    edited = pyqtSignal()               # the clip's files changed on disk
    history_changed = pyqtSignal()      # undo/redo availability moved

    def __init__(self, history, noun="clip", show_levels=False, parent=None):
        super().__init__(parent)
        self.history = history
        self.noun = noun
        # Asked for by screens that own a threshold control. Elsewhere it is a
        # strip of chart nothing on the page can act on.
        self.lane = None
        self.split = None
        self._show_levels = show_levels
        # Where to look up the clip's srt after an undo restores it. The two
        # views resolve it differently, so the host supplies it.
        self.srt_provider = lambda: None
        # What to suggest when the whole clip is selected for deletion; only the
        # host knows which of its own controls does that job.
        self.whole_clip_hint = ""

        self.wav_path = None
        self.label = None
        self.worker = None
        # Host work that rewrites the same files (a re-detect). The buttons grey
        # out for it, but the keyboard reaches every slot directly, so the state
        # has to be readable and not just drawn.
        self._locked = False

        # view toggles (mirror AudioGraph defaults)
        self._norm = False
        self._graph_display = GRAPH_DISPLAY_WAVEFORM

        # playback
        self._samples = None
        self._sample_rate = None
        self._duration = 0.0
        self._playing = False
        self._playhead_position = 0.0
        self._stop_at = None
        self._output_latency = 0.0     # of the current play
        self._playhead_timer = QTimer(self)
        self._playhead_timer.setInterval(16)
        self._playhead_timer.timeout.connect(self._tick)
        self._play_clock = QElapsedTimer()

        # the visible window when a cut started, and what the cut removed
        self._view_before_cut = None
        self._cut_applied = False
        self._cut_note = ""

        self._setup_ui()

    # ---- ui ------------------------------------------------------------

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.audio_graph = AudioGraph()
        self.audio_graph.seek_requested.connect(self.on_seek)

        if self._show_levels:
            self.lane = LevelLane(flexible=True)
            self.lane.link_x(self.audio_graph.plot)
            self.split = LaneSplitter(self.audio_graph, self.lane, "clip")
            root.addWidget(self.split, 1)
        else:
            root.addWidget(self.audio_graph, 1)

        # Above the audio, one kind of thing per region: Play at the left,
        # what to do with the selection in the middle, and the screen adds its
        # view options at the right (toolbar_layout). A widget, so a screen
        # can move it.
        self.toolbar = QWidget()
        row = self.toolbar_layout = QHBoxLayout(self.toolbar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        def button(text, slot, tip, checkable=False):
            btn = QPushButton(text)
            btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            btn.setToolTip(tip)
            btn.setCheckable(checkable)
            btn.clicked.connect(slot)
            row.addWidget(btn)
            return btn

        # transport
        self.play_btn = button("Play", self.toggle_play,
                               "Play, or play the selection - Space")
        self.play_btn.setIcon(icons.play())
        # Pinned, or the row shifts sideways the moment playback starts.
        self._play_labels = ("Play", "Stop")
        components.lock_width(self.play_btn, *self._play_labels, floor=110)
        row.addStretch()

        # the selection, and undoing what was done to it
        self.zoom_btn = button("Zoom", self.toggle_zoom,
                               f"Zoom to the selection, or the whole {self.noun} - Z")
        self._delete_tip = "Remove the selected range - Del"
        self.delete_btn = button("Delete selection", self.delete_selection,
                                 self._delete_tip)
        row.addSpacing(12)

        # history
        self.undo_btn = button("Undo", self.undo, "Undo the last edit - Ctrl+Z")
        self.redo_btn = button("Redo", self.redo, "Redo - Ctrl+Y")

        row.addStretch()
        root.insertWidget(0, self.toolbar)

    # ---- binding a clip -------------------------------------------------

    def open(self, wav_path, srt_path, label, reset_view=True):
        """Show a clip. ``reset_view`` False keeps the current zoom."""
        self.stop_playback()
        self.wav_path = wav_path
        self.label = label
        self._cut_note = ""
        self._view_before_cut = None
        self._samples = None
        self._playhead_position = 0.0
        self._stop_at = None
        view = None if reset_view else self.audio_graph.view_range()
        self.audio_graph.load(wav_path, srt_path, label, view=view)
        self.refresh_levels()
        if reset_view:
            self.audio_graph.zoom_to_full()
        self.audio_graph.set_busy(False)
        self.refresh_history_buttons()

    def refresh_levels(self):
        """Recompute the lane from disk. Cheap next to a re-detect, and a trim
        or an undo changes the audio under it."""
        if self.lane is None:
            return
        if not self.wav_path:
            self.lane.clear()
            return
        self.lane.set_levels(*levels.frame_dbfs(self.wav_path))

    def set_regions(self, srt_path):
        """Refresh only the detection overlay."""
        self.audio_graph.load_regions(srt_path, self.label)

    def clear(self):
        self.stop_playback()
        self.wav_path = None
        self._samples = None
        self._cut_note = ""
        self._locked = False
        self.audio_graph.set_busy(False)
        if self.lane is not None:
            self.lane.clear()

    # ---- enabling -------------------------------------------------------

    def set_busy(self, busy, message=""):
        """Host work that reprocesses the clip (re-detection) uses this too, so
        the plot is inert for the whole of it and not just for our own edits."""
        self._locked = busy
        self.audio_graph.set_busy(busy, message)
        if self.lane is not None:
            self.lane.setEnabled(not busy)
        for btn in (self.play_btn, self.zoom_btn):
            btn.setEnabled(not busy)
        self.delete_btn.setEnabled(not busy)
        if busy:
            self.undo_btn.setEnabled(False)
            self.redo_btn.setEnabled(False)
        else:
            self.refresh_history_buttons()

    def is_busy(self):
        """Our own trim, or a host pass over the same files. Either way nothing
        may start a second write - X and Ctrl+Z do not go through the buttons."""
        return self.worker is not None or self._locked

    # ---- view toggles ---------------------------------------------------

    def toggle_zoom(self):
        self.audio_graph.toggle_zoom()

    def deselect_or_start(self):
        """Esc: drop the selection if there is one, else jump to the start."""
        if self.audio_graph.selection() is not None:
            self.audio_graph.clear_selection()
        else:
            self.on_seek(0.0)

    def toggle_normalize(self):
        self._norm = not self._norm
        self.audio_graph.set_normalized(self._norm)

    def toggle_spectrum(self):
        self.set_graph_display(GRAPH_DISPLAY_SPECTROGRAM
                               if self._graph_display == GRAPH_DISPLAY_WAVEFORM
                               else GRAPH_DISPLAY_WAVEFORM)

    def set_graph_display(self, graph_display):
        self._graph_display = graph_display
        self.audio_graph.set_graph_display(graph_display)

    def toggle_levels(self):
        """Collapse the lane out of the way, or bring it back where you left it."""
        if self.split is None:
            return
        self.split.toggle_lane()

    def toggle_regions(self):
        self.set_regions_visible(not self.regions_visible())

    def set_regions_visible(self, visible):
        self.audio_graph.set_regions_visible(visible)

    def regions_visible(self):
        return self.audio_graph.regions_visible()

    def graph_display(self):
        return self._graph_display

    def normalized(self):
        return self._norm

    def levels_visible(self):
        return self.split is not None and self.split.lane_visible()

    def add_view_options(self, bar, enabled=lambda: True):
        """This clip's display options, into the view bar its screen shows."""
        bar.add_choice(
            [("Waveform", "S", GRAPH_DISPLAY_WAVEFORM),
             ("Spectrogram", "S", GRAPH_DISPLAY_SPECTROGRAM)],
            self.graph_display, self.set_graph_display, enabled)
        # Spectrograms are always scaled to the loudest bin.
        bar.add_toggle("Normalize", "N", self.normalized, self.toggle_normalize,
                       lambda: enabled() and self._graph_display == GRAPH_DISPLAY_WAVEFORM)
        bar.add_toggle("Detection", "D",
                       self.regions_visible, self.toggle_regions, enabled)
        if self._show_levels:
            bar.add_toggle("Levels", "L", self.levels_visible,
                           self.toggle_levels, enabled)

    def keybinding_hint(self):
        levels = "  ·  L levels" if self._show_levels else ""
        return ("Space play  ·  click to seek  ·  X delete selection  ·  "
                "Z zoom  ·  N normalize  ·  S spectrogram  ·  D detection" + levels +
                "  ·  Esc deselect/start  ·  Ctrl+Z/Y undo")

    # ---- delete ---------------------------------------------------------

    def delete_selection(self):
        if self.is_busy() or not self.wav_path:
            return
        sel = self.audio_graph.selection()
        if not sel or sel[1] - sel[0] <= 0:
            self.status.emit(f"Select part of the {self.noun} first, then Delete.")
            return
        # A clip trimmed to nothing is a wav with no frames, which every view
        # downstream has to special-case. A drag across the whole thing still
        # reaches it (the selection auto-scrolls), so it's refused here.
        if sel[0] <= 0.0 and sel[1] >= self.audio_graph.duration() - 1e-3:
            self.status.emit(f"That's the whole {self.noun}. "
                             f"{self.whole_clip_hint}".strip())
            return
        # No confirm dialog - this is undoable (Ctrl+Z). Confirms are reserved
        # for non-undoable deletes (whole recording / sound / model).
        self.stop_playback()
        self.history.checkpoint()
        # Kept until the cut lands so the view can be mapped through it, and so a
        # failed trim leaves the selection where it was to retry.
        self._view_before_cut = self.audio_graph.view_range()
        self._cut_applied = False
        self.audio_graph.mark_pending_cut(*sel)
        self.set_busy(True, "Deleting…")
        self.status.emit("Deleting…")
        self.worker = TrimWorker(self.wav_path, self.label, [sel])
        self.worker.trimmed.connect(self._on_trim_audio)
        self.worker.finished_ok.connect(self._on_trim_done)
        self.worker.failed.connect(self._on_trim_failed)
        self.worker.start()

    def _finish_worker(self):
        """Tear a finished thread down safely. The result signal fires before
        run() returns, so wait() before dropping the reference or a
        still-running QThread gets deleted (a hard crash)."""
        w = self.worker
        self.worker = None
        if w is not None:
            w.wait()
            w.deleteLater()

    def _on_trim_audio(self, cut_start, removed, new_duration):
        """The wav is rewritten; detection is still running. Show the new audio
        now, at the same zoom, with the playhead parked on the seam. The overlay
        is dropped rather than left at offsets the cut has invalidated."""
        view = view_after_cut(self._view_before_cut or self.audio_graph.view_range(),
                              cut_start, removed, new_duration)
        self.audio_graph.load(self.wav_path, None, self.label, view=view)
        self.refresh_levels()                  # the audio under the lane changed
        self.set_busy(True, "Re-detecting…")   # load repositions the scrim
        self.audio_graph.clear_selection()
        self.audio_graph.flash_seam(cut_start)
        self.audio_graph.set_playhead(cut_start)
        self._samples = None          # the samples changed under us
        self._playhead_position = cut_start
        self._stop_at = None
        self._cut_applied = True
        self._cut_note = (f"Removed {removed:.2f} s at {cut_start:.2f} s. "
                          f"{new_duration:.2f} s left.")
        self.status.emit(f"{self._cut_note}  Re-detecting…")

    def _on_trim_done(self, srt_path):
        self._finish_worker()
        self.audio_graph.load_regions(srt_path, self.label)
        self.set_busy(False)
        self.edited.emit()
        self.history_changed.emit()
        self.status.emit(f"{self._cut_note}  Space to hear the join, "
                         f"Ctrl+Z to undo.")

    def _on_trim_failed(self, message, changed=False):
        """A trim can fail after audio is written: re-detection dies, or one mic
        file of several is done. Keep the checkpoint whenever anything was
        written, or Ctrl+Z stops reaching a change that happened."""
        self._finish_worker()
        if not self._cut_applied and not changed:
            self.history.discard_last_checkpoint()
        self.set_busy(False)
        self.history_changed.emit()
        if changed and not self._cut_applied:
            # The wav on screen was rewritten before a later mic's failed
            self.audio_graph.load(self.wav_path, self.srt_provider(), self.label,
                                  view=self.audio_graph.view_range())
            self.refresh_levels()
            self._samples = None
        if self._cut_applied or changed:
            self.edited.emit()
            self.status.emit(f"{self._cut_note}  Detection is out of date.")
            QMessageBox.warning(self, "Couldn't re-detect",
                                f"{message}\nThe audio was cut. Ctrl+Z undoes it.")
        else:
            self.status.emit("")
            QMessageBox.warning(self, "Couldn't delete", message)

    # ---- undo / redo ----------------------------------------------------

    def refresh_history_buttons(self):
        allowed = not self.is_busy()
        self.undo_btn.setEnabled(allowed and self.history.can_undo())
        self.redo_btn.setEnabled(allowed and self.history.can_redo())

    def undo(self):
        if self.is_busy() or not self.history.can_undo():
            return
        self.stop_playback()
        self.history.undo()
        self._reload_after_history("Undone.")

    def redo(self):
        if self.is_busy() or not self.history.can_redo():
            return
        self.stop_playback()
        self.history.redo()
        self._reload_after_history("Redone.")

    def _reload_after_history(self, message):
        self._cut_note = ""         # no longer describes what is on screen
        # Hold the zoom: undoing a cut should show you the seam coming back, not
        # the whole clip again.
        self.audio_graph.load(self.wav_path, self.srt_provider(), self.label,
                              view=self.audio_graph.view_range())
        self.refresh_levels()
        self._samples = None
        self.edited.emit()
        self.refresh_history_buttons()
        self.history_changed.emit()
        self.status.emit(message)

    # ---- playback -------------------------------------------------------

    def _ensure_audio(self):
        if self._samples is not None:
            return
        samples, sr = self.audio_graph.playback_audio()
        self._samples = samples
        self._sample_rate = sr
        self._duration = self.audio_graph.duration()

    def on_seek(self, seconds):
        """Clicking the waveform moves the playhead, and playing carries on
        from there."""
        self._ensure_audio()
        self._playhead_position = max(0.0, min(seconds, self._duration))
        self.audio_graph.set_playhead(self._playhead_position)
        if self._playing:
            self.play()

    def toggle_play(self):
        if self.is_busy():
            return      # the samples are being rewritten under us
        if self._playing:
            self.stop_playback()
        else:
            self.play()

    def play(self):
        self._ensure_audio()
        if self._samples is None or not self._sample_rate:
            return
        sel = self.audio_graph.selection()
        if sel and sel[1] - sel[0] > 0:
            self._playhead_position, self._stop_at = sel
        else:
            self._stop_at = None
            self._playhead_position = max(0.0, min(self._playhead_position, self._duration))
        start = int(self._playhead_position * self._sample_rate)
        end = int(self._stop_at * self._sample_rate) if self._stop_at else len(self._samples)
        try:
            self._output_latency = playback.play(self._samples[start:end], self._sample_rate)
        except playback.PlaybackError:
            self.status.emit("That playback device would not open. "
                             "Pick another under Audio, top right.")
            return
        self._playing = True
        self.play_btn.setText(self._play_labels[1])
        self.play_btn.setIcon(icons.stop())
        self.audio_graph.set_playhead(self._playhead_position)
        self._play_clock.restart()
        self._playhead_timer.start()

    def stop_playback(self):
        if self._playing:
            playback.stop()
        self._show_stopped()

    def _show_stopped(self):
        self._playing = False
        self._playhead_timer.stop()
        self.play_btn.setText(self._play_labels[0])
        self.play_btn.setIcon(icons.play())

    def _heard_position(self):
        """Where playback has actually reached, in seconds. Audio leaves the
        device a buffer after play(), so subtract that latency or the playhead
        runs ahead of what you're hearing."""
        return self._playhead_position + max(0.0, self._play_clock.elapsed() / 1000.0 - self._output_latency)

    def _tick(self):
        pos = self._heard_position()
        limit = self._stop_at if self._stop_at is not None else self._duration
        if pos >= limit:
            # The playback thread finishes the stream itself. Aborting here would race it
            self.audio_graph.set_playhead(limit)
            self._show_stopped()
            return
        self.audio_graph.set_playhead(pos)
        if playback.failed_mid_play():
            self._show_stopped()

    def refresh_theme(self):
        """Icons take their colour from the theme, and a new font changes the
        width the label needs, so both are rebuilt."""
        self.play_btn.setIcon(icons.stop() if self._playing else icons.play())
        components.lock_width(self.play_btn, *self._play_labels, floor=110)

    def cleanup(self):
        self.stop_playback()
        # Unlink first, or pyqtgraph paints a ViewBox that has already gone.
        if self.lane is not None:
            self.lane.cleanup()
        self.audio_graph.cleanup()
