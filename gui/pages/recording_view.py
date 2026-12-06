"""Dedicated recording view - a record/review/edit loop.

A "take" is a single growing WAV: each Record->Pause captures a segment; the
first becomes the take, later ones are appended onto it (AppendWorker). While
paused the whole take shows in the interactive audio graph, so play/scrub/Delete
(TrimWorker) operate on a static file - no mid-stream splicing. The take lives
in the sound from the first segment on, so it's always saved.

Recording is always automatic, as on the CLI. Pausing swaps the live monitor
for the same two widgets Sounds -> Edit uses, a ``ClipEditorWidget`` and a
``DetectionPanel``, so the threshold can be adjusted the moment you can see what
detection missed, without going to another screen.
"""
import os
import time
import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QShortcut, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton,
    QLineEdit, QGroupBox, QFormLayout, QMessageBox
)

from config.config import RATE, MS_PER_FRAME
from gui import components, icons, theme
from gui.services import audio_devices
from gui.widgets.waveform import WaveformWidget
from gui.widgets.view_bar import ViewBar
from gui.widgets.audio_menu import MicPicker
from gui.widgets.elided_label import ElidedLabel
from gui.widgets.audio_graph import GRAPH_DISPLAY_SPECTROGRAM, GRAPH_DISPLAY_WAVEFORM
from gui.widgets.clip_editor import ClipEditorWidget
from gui.widgets.detection_panel import DetectionPanel
from gui.widgets.strategy_combo import default_strategy
from gui.widgets.level_lane import LaneSplitter, LevelLane
from gui.widgets.level_meter import LevelMeter
from gui.workers.mic_stream import MicStream
from gui.widgets.confirm_dialog import confirm_destructive
from gui.workers.audio_worker import AudioWorker
from gui.workers.segment_worker import (AppendWorker, has_manual_override,
                                        read_override)
from gui.services import library_ops
from gui.services.undo import UndoHistory
from lib.srt import ms_to_srt_timestring, get_label_ranges_in_srt
from lib.print_status import get_quantity_rating, QUANTITIES


def _toward_next(quantity, pct):
    """The "40% → Good" line under a rating; nothing once it is Excellent.
    Its own line: beside "Not enough" it is wider than the panel."""
    names = list(QUANTITIES.values())
    if quantity == QUANTITIES["excellent"]:
        return ""
    return "\n" + f"{round(pct)}% → {names[names.index(quantity) + 1]}"


# While automatic detection has no line yet: about ten sounds in.
LEARNING_HINT = "Learning your level, keep going."
# How fast the meter falls back after a peak, per tick, so a pop is readable.
METER_FALL_DB = 3.0
METER_TICK_MS = 50
# How long Record waits on an extra mic that is open but silent. Bluetooth
# takes up to 3 s to wake.
EXTRA_MIC_WAIT_S = 5.0


def _quality_from_snr(snr, ms_recorded):
    """Mirror lib/print_status quality bands (needs a few seconds of audio)."""
    if ms_recorded <= 10000:
        return "-", theme.colors()["text_dim"]
    t = theme.colors()
    # Ends from the theme, graded middle colors literal.
    bands = [(25, "Excellent", t["ok"]), (20, "Great", t["ok"]),
             (15, "Good", "#5ac8e0"), (10, "Average", "#e0b020"),
             (7, "Poor", "#e0853a")]
    for threshold, name, color in bands:
        if snr >= threshold:
            return name, color
    return "Unusable", t["bad"]


class RecordingView(QWidget):
    done = pyqtSignal(str)   # left the view; arg = label to select (may be "")
    keybindings_changed = pyqtSignal()  # state changed -> status bar should refresh

    def __init__(self, app_state, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.worker = None              # primary AudioWorker (drives the UI)
        self._seg_worker = None         # AppendWorker; the editor owns trims
        self.history = UndoHistory()
        self._label = None
        self._new_mode = False
        self._take_wav = None           # the growing take file, or None
        self._take_srt = None
        # multi-mic session: extras record in parallel, one take file per mic
        self._session_mics = None       # (primary, [extras]) locked at first segment
        self._extra_workers = []        # live AudioWorkers for extra mics
        self._extras_discarded = False  # the primary failed, so drop what they record
        self._extras_failed = []        # why extra mics in this segment didn't open
        self._extra_takes = {}          # mic index -> {"wav": ..., "srt": ...}
        self._extra_seg_workers = []    # AppendWorkers stitching extra takes
        # Extra mics' appends wait for the main mic's undo checkpoint, and
        # review waits for them: they rewrite files of the same take.
        self._extra_appends = []
        self._main_settled = False
        self._awaiting_extras = False
        self._after_hint = ""
        self._resuming = False
        self._retiring = []             # stopped workers still finishing
        self._pending_action = None     # 'pause' | 'done' while a segment stops
        self._exit_after_apply = False  # leaving, once the re-detect we asked for lands
        self._state = "idle"
        # Whether the mic behind the current "recording" state has delivered,
        # how loudly the view is saying it has not, and what it says.
        self._stream_live = False
        self._wait_tier = 0          # 0 none, 1 veil, 2 words, 3 warning
        self._waiting = self._WAITING
        self._mic_words_timer = QTimer(self)
        self._mic_words_timer.setSingleShot(True)
        self._mic_words_timer.timeout.connect(self._on_mic_words)
        self._mic_slow_timer = QTimer(self)
        self._mic_slow_timer.setSingleShot(True)
        self._mic_slow_timer.timeout.connect(self._on_mic_slow)
        self._last_status_draw = 0.0
        # Counted live off the detection flag, replaced at Pause by the
        # re-judge of the whole take.
        self._live_sounds = 0
        self._was_detected = False
        # Loudest frame since the panel drew. Sampling one frame per redraw
        # mostly shows the silence between two-frame pops.
        self._peak_dbfs = None
        # The take's own threshold while resuming it, or None for automatic,
        # whose line follows what detection settles on.
        self._live_threshold = None
        # Automatic, and no line settled yet: the bars so far are a guess.
        self._learning_level = False
        # The open mics for this visit; see _sync_mic.
        self._mic = None
        self._mic_failed = False
        self._extra_mics = {}           # device -> MicStream, opened with the main one
        self._extras_opened_at = 0.0
        self._meter_shown = None
        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(METER_TICK_MS)
        self._meter_timer.timeout.connect(self._on_meter_tick)

        self._setup_ui()
        app_state.audio_rescan_starting.connect(self._close_mic)
        QApplication.instance().aboutToQuit.connect(self._close_mic)

    # ---- entry points (called by MainWindow) --------------------------

    def start_for(self, label):
        """Add a recording to an existing sound (as a new take)."""
        self._new_mode = False
        self._label = label
        self.name_row.setVisible(False)
        self.title.setText(f"Record:  {label}")
        self._reset(take=None)

    def start_new(self):
        """Create a brand-new sound by recording it."""
        self._new_mode = True
        self._label = None
        self.name_row.setVisible(True)
        self.name_input.clear()
        self.title.setText("New sound")
        self._reset(take=None)

    # ---- ui ------------------------------------------------------------

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        top = QHBoxLayout()
        back = QPushButton("← Back to Sounds")
        back.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        back.clicked.connect(self._on_back)
        top.addWidget(back)
        # Takes all the room left, and elides: sound names run long.
        self.title = ElidedLabel("Record")
        self.title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.title.setStyleSheet(components.heading_style("title"))
        top.addWidget(self.title, 1)
        # Filled in once the editor exists, below.
        self.view_bar = ViewBar()
        # The take is written as it records, so Back and Finish both keep it.
        # Said here, or Back reads as "and lose it".
        self.saved_label = QLabel("✓ Saved")
        self.saved_label.setStyleSheet(f"color: {theme.colors()['ok']};")
        top.addWidget(self.saved_label)
        top.addSpacing(12)
        self.state_label = QLabel("")
        self.state_label.setStyleSheet("font-weight: bold;")
        top.addWidget(self.state_label)
        root.addLayout(top)

        # New-sound name row (hidden otherwise)
        self.name_row = QWidget()
        name_layout = QHBoxLayout(self.name_row)
        name_layout.setContentsMargins(0, 0, 0, 0)
        name_layout.addWidget(QLabel("Sound name:"))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("e.g. pop")
        name_layout.addWidget(self.name_input)
        name_layout.addStretch()
        root.addWidget(self.name_row)

        # Before the first take, the mics are picked right here: the Audio
        # panel's controls and settings, where a wrong mic is worth catching.
        # Recording locks them, and the take's toolbar takes this place.
        self.mic_picker = MicPicker(self.app_state, one_line=True, max_rows=8)
        # So a wrong or muted mic shows before the take, not after it.
        self.meter_bar = LevelMeter()
        self.meter_value = QLabel("")
        self.mic_picker.add_row("Mic level", self.meter_bar, self.meter_value)
        root.addWidget(self.mic_picker)
        self.app_state.audio_devices_changed.connect(self.refresh_mics)

        # Center: live monitor (recording) OR interactive audio graph (review)
        # Toolbar above the audio and its status, live or the take: the take's
        # tools on the left once there is one, view options on the right
        # throughout. Full width, or the two crowd each other out.
        self.content_bar = QWidget()
        content_bar = QHBoxLayout(self.content_bar)
        content_bar.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.content_bar)
        center = QHBoxLayout()
        left = QVBoxLayout()
        self.waveform = WaveformWidget()
        # The trace says what was recorded. This says what detection will call
        # sound, while there is still time to change it.
        self.level_lane = LevelLane(flexible=True)
        self.level_lane.link_x(self.waveform.get_plot_widget())
        # Recording is always automatic, as on the CLI: the line is a readout
        # of what detection settled on, drawn once it has. Adjust after Pause.
        self.level_lane.set_mode("auto")
        self.level_lane.set_editable(False)
        self.level_lane.set_line_visible(False)
        self.live = LaneSplitter(self.waveform, self.level_lane, "live")
        left.addWidget(self.live, 1)
        # Kept after Pause: that is when you most want to look at it.
        self.editor = ClipEditorWidget(self.history, noun="take", show_levels=True)
        self.editor.setVisible(False)
        self.editor.srt_provider = lambda: self._srt_for(self._take_wav)
        self.editor.whole_clip_hint = "Start over deletes it."
        self.editor.status.connect(self.hint_text)
        self.editor.edited.connect(self._on_editor_edited)
        self.editor.history_changed.connect(self.keybindings_changed.emit)
        left.addWidget(self.editor, 1)
        # The toolbar takes the spare width, so its middle group centres as
        # in Edit; the spacer holds the view options right while it's hidden.
        content_bar.addWidget(self.editor.toolbar, 1)
        content_bar.addStretch()
        content_bar.addWidget(self.view_bar)
        self._add_view_options()
        # The same panel Sounds -> Edit uses. Pause is when you can still see
        # what detection missed and record it again, so it belongs here too.
        self.detection = DetectionPanel(self.history)
        self.detection.attach_lane(self.editor.lane)
        self.detection.host_busy = lambda: (self._seg_worker is not None
                                            or self.editor.is_busy())
        self.detection.setVisible(False)
        self.detection.status.connect(self.hint_text)
        self.detection.busy_changed.connect(self._on_detection_busy)
        self.detection.changed.connect(self._on_detection_changed)
        self.detection.finished.connect(self._on_detection_finished)
        # An undo or a trim rewrites the files the panel is reporting on.
        self.editor.history_changed.connect(self.detection.resync)
        left.addWidget(self.detection)
        center.addLayout(left, 3)
        self.status_panel = self._build_status_panel()
        center.addWidget(self.status_panel, 1)
        root.addLayout(center, 1)

        # Controls
        controls = QHBoxLayout()
        self.record_btn = QPushButton("Record")
        # Pinned across all three labels, or Pause shoves Start over along.
        components.lock_width(self.record_btn, "Record", "Pause", "Resume",
                              "Cancel", floor=150)
        self.record_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.record_btn.clicked.connect(self._on_primary)
        controls.addWidget(self.record_btn)
        self.start_over_btn = QPushButton("Start over")
        self.start_over_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.start_over_btn.setIcon(icons.restart())
        self.start_over_btn.setToolTip("Delete this whole take and start again")
        self.start_over_btn.clicked.connect(self._on_start_over)
        controls.addWidget(self.start_over_btn)

        # Play / select / delete / undo live on the editor's own row, under the
        # take, so they sit with what they act on rather than beside Record.
        self.hint = QLabel("")
        self.hint.setStyleSheet(f"color: {theme.colors()['text_dim']};")
        # Wraps rather than being cut off beside Finish on a narrow window.
        self.hint.setWordWrap(True)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        controls.addWidget(self.hint, 1)
        controls.addSpacing(16)
        # Finish is the way out once there is something to keep, set apart from
        # the take-editing controls. Before Record, Back is the way out.
        self.finish_btn = QPushButton("Finish")
        self.finish_btn.setMinimumWidth(130)
        self.finish_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.finish_btn.clicked.connect(self._on_done)
        controls.addWidget(self.finish_btn)
        root.addLayout(controls)

        # Space = pause while recording / play-pause while reviewing.
        # X (or Delete/Backspace) = delete the current selection while reviewing.
        # Every clip key is the editor's, but only while reviewing - Space means
        # "pause" mid-recording, and the rest have nothing to act on.
        def in_review(slot):
            return lambda: self._state == "review" and slot()

        for seq, slot in (
                ("Space", self._on_space),
                ("R", self._on_primary),
                ("X", in_review(self.editor.delete_selection)),
                ("Del", in_review(self.editor.delete_selection)),
                ("Backspace", in_review(self.editor.delete_selection)),
                ("N", in_review(self._synced(self.editor.toggle_normalize))),
                ("S", in_review(self._synced(self.editor.toggle_spectrum))),
                ("L", self._synced(self._toggle_levels)),
                ("D", self._synced(self._toggle_detection)),
                ("Esc", in_review(self.editor.deselect_or_start)),
                ("Z", in_review(self.editor.toggle_zoom)),
                ("Ctrl+Z", in_review(self.editor.undo)),
                ("Ctrl+Y", in_review(self.editor.redo)),
                ("Ctrl+Shift+Z", in_review(self.editor.redo))):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)

        self._set_state("idle")

    def _build_status_panel(self):
        group = QGroupBox("Live status")
        form = QFormLayout(group)
        form.setSpacing(8)
        dim = theme.colors()["text_dim"]

        def value_label():
            lbl = QLabel("-")
            lbl.setStyleSheet(
                f"color: {theme.colors()['text_bright']}; font-weight: bold;")
            # Wraps rather than clips when the window or the interface scale
            # leaves the value column short.
            lbl.setWordWrap(True)
            return lbl

        self.v_time = value_label()
        self.v_quality = value_label()
        self.v_dbfs = value_label()
        self.v_noise = value_label()
        self.v_snr = value_label()
        self.v_detected = value_label()
        self.v_sounds = value_label()
        self.v_quantity = value_label()
        self.v_type = value_label()
        for caption, widget in (("Recorded", self.v_time),
                                ("Sound quality", self.v_quality),
                                ("Level (dBFS)", self.v_dbfs),
                                ("Noise floor", self.v_noise),
                                ("SNR", self.v_snr),
                                ("Detected sound", self.v_detected),
                                ("Sounds", self.v_sounds),
                                ("Data quantity", self.v_quantity),
                                ("Type", self.v_type)):
            cap = QLabel(caption + ":")
            cap.setStyleSheet(f"color: {dim};")
            form.addRow(cap, widget)
        group.setMaximumWidth(320)
        return group

    @property
    def _waiting_message(self):
        text, colour = self._waiting
        return text, theme.colors()[colour]

    def _on_stream_ready(self):
        """The primary mic is delivering. Only now is anything being kept."""
        self._stop_wait_timers()
        if self._state != "recording":
            return
        self._stream_live = True
        self._wait_tier = 0
        self._set_state("recording")
        self.hint.setText(self._recording_hint())

    def _recording_hint(self):
        extras = len(self._extra_workers)
        middle = (LEARNING_HINT if self._learning_level
                  else "Space (or Pause) to stop and review.")
        return ((f"Recording with {1 + extras} mics… " if extras else "Recording… ")
                + middle
                + "".join(f" {message} Recording without it." for message in self._extras_failed))

    def _stop_wait_timers(self):
        self._mic_words_timer.stop()
        self._mic_slow_timer.stop()

    def _on_mic_words(self):
        """Long enough to be worth explaining, so the veil gets its words."""
        if self._state != "recording" or self._stream_live:
            return
        self._wait_tier = 2
        self._waiting = self._WAITING
        self._set_state("recording")
        self.hint.setText("Waiting for mic…")

    def _on_mic_slow(self):
        """Past MIC_SLOW_MS with nothing. Say so, but keep waiting: a link that
        arrives at eight seconds still records fine, and tearing the take down
        would throw away a mic that was merely slow."""
        if self._state != "recording" or self._stream_live:
            return
        self._wait_tier = 3
        self._waiting = self._WAITING_SLOW
        self._set_state("recording")
        self.hint.setText("Waiting for mic…")

    def _on_frame_level(self, seconds, dbfs):
        """Every frame, from the frame the detector judged."""
        self.level_lane.push_level(seconds, dbfs)
        self._peak_dbfs = dbfs if self._peak_dbfs is None else max(self._peak_dbfs, dbfs)

    def _count_sound(self, _frame, detected):
        """Rising edge of the detection flag. Provisional like the bands it
        counts: Pause re-judges the take and overwrites it."""
        if detected and not self._was_detected:
            self._live_sounds += 1
            self.v_sounds.setText(str(self._live_sounds))
        self._was_detected = detected

    def _take_summary(self):
        """``(sounds, ms)`` in the take's srt, or None.

        Pause throws the live running total away and re-judges from 0:00, so
        left alone the panel shows a number nothing on screen agrees with.
        """
        if not self._take_srt or not os.path.isfile(self._take_srt):
            return None
        try:
            ranges = get_label_ranges_in_srt(self._label or "", self._take_srt, MS_PER_FRAME)
        except Exception:
            return None
        return len(ranges), sum(end - start for start, end in ranges)

    def _show_take_summary(self):
        """Replace the live counters with what the re-judge produced."""
        summary = self._take_summary()
        if summary is None:
            return
        sounds, ms = summary
        self._live_sounds = sounds
        self.v_detected.setText(ms_to_srt_timestring(ms, False))
        self.v_sounds.setText(str(sounds))
        quantity, pct = get_quantity_rating(ms)
        tail = _toward_next(quantity, pct)
        self.v_quantity.setText(quantity + tail)
        # What detection settled on for the whole take, set or found. Live,
        # the type is only judged once 22.5 s into a segment, so without this
        # it reads "determining…" for good after a short one.
        _threshold, duration_type = read_override(self._take_wav)
        self.v_type.setText(duration_type or "needs more sounds")

    def _bind_review_detection(self):
        """Hand the take to the detection panel after Pause. It reads the floor
        the recorder settled on out of the take's thresholds file."""
        if not self._take_wav:
            return
        self.detection.bind(self._take_wav, self._label)

    def _on_detection_busy(self, busy, message):
        if busy:
            self.stop_playback()
        self.editor.set_busy(busy, message)
        # Resuming or deleting mid-pass would race the files being rewritten.
        self.record_btn.setEnabled(not busy)
        self.start_over_btn.setEnabled(not busy)
        self.finish_btn.setEnabled(not busy)
        self.keybindings_changed.emit()

    def _on_detection_changed(self, srt_path):
        """A new srt for the take. The audio did not move, so the zoom and the
        playhead stay where they were."""
        self.app_state.recordings_changed.emit()
        self._take_srt = srt_path or self._srt_for(self._take_wav)
        self.editor.set_regions(self._take_srt)
        self._show_take_summary()

    def refresh_mics(self):
        """Once a take exists the session's mics are locked so every segment
        of the take uses the same devices - the Audio menu greys them out
        until reset."""
        locked = self._session_mics is not None
        if locked != audio_devices.mics_locked:
            audio_devices.lock_mics(locked)
            self.app_state.audio_devices_changed.emit()
        self._sync_mic_area()

    def _before_first_take(self):
        return (self._session_mics is None and self._take_wav is None
                and self._state == "idle")

    def _sync_mic_area(self):
        """Mics and their level before anything is recorded; the take's
        toolbar after."""
        had_focus = self._focus_inside()
        before = self._before_first_take()
        if before and not self.mic_picker.isVisible():
            self.mic_picker.populate()
        self.mic_picker.setVisible(before)
        # The take's tools and view options, once paused. Recording shows
        # only the live view.
        self.content_bar.setVisible(self._state == "review")
        self._keep_focus(had_focus)
        self._sync_mic()

    # ---- the one open mic ------------------------------------------------

    def _sync_mic(self):
        """Open the mics once per visit and keep them open: the meter reads
        the main one, and every segment records from them, so a Bluetooth link
        pays its wake-up on arrival instead of at each Record and Resume. Extra
        mics too, or they would start a warm-up later than the main one and
        every cut would land in the wrong place on them. Reopens only for
        another mic, which is only possible before the first take."""
        if not self.isVisible() or self.worker is not None:
            return      # recording: a mic that failed is the recorder's to open
        device, extras = (self._session_mics if self._session_mics is not None
                          else audio_devices.recording_mics())
        for d in [d for d in self._extra_mics if d not in extras]:
            self._stop_mic(self._extra_mics.pop(d))
        for d in extras:
            if d not in self._extra_mics:
                self._extra_mics[d] = MicStream(d)
                self._extra_mics[d].start()
                self._extras_opened_at = time.monotonic()
        if self._mic is not None and self._mic.device_index == device:
            return
        self._close_main_mic()
        self._mic_failed = False
        self._mic = MicStream(device)
        self._mic.failed.connect(self._on_mic_failed)
        self._mic.start()
        self._meter_shown = None
        self.meter_value.setText("Waiting for mic…")
        self._meter_timer.start()
        if self._state == "idle":   # another mic: the gate closes until it delivers
            self.record_btn.setEnabled(False)
            self.record_btn.setToolTip("Waiting for the mic")

    def _close_mic(self):
        """Before a rescan, on leaving, on quit. Never under a recording: the
        callers stop the workers first."""
        self._close_main_mic()
        for mic in self._extra_mics.values():
            self._stop_mic(mic)
        self._extra_mics = {}

    def _close_main_mic(self):
        self._meter_timer.stop()
        mic, self._mic = self._mic, None
        if mic is not None:
            self._stop_mic(mic)
        self.meter_bar.set_level(None)

    def _stop_mic(self, mic):
        mic.request_stop()
        mic.wait(3000)
        self._retire(mic)

    def _on_mic_failed(self, reason):
        """Left closed: the recorder opens its own at Record and says why if
        that fails too."""
        self._meter_timer.stop()
        self.meter_value.setText(f"Couldn't open mic ({reason})")
        self._mic_failed = True
        if self._state == "idle":
            self.record_btn.setEnabled(True)
            self.record_btn.setToolTip("")

    def _mic_ready(self):
        """Record's gate: every mic delivering, or the take would start later
        on a slow one. Open after a failure too, or nothing could say why."""
        if self._mic_failed:
            return True
        # Not forever: an extra that opens but never delivers would grey out
        # Record with the main mic working.
        patient = time.monotonic() - self._extras_opened_at < EXTRA_MIC_WAIT_S
        return (self._mic is not None and self._mic.delivering
                and all(m.delivering or not m.isRunning() or not patient
                        for m in self._extra_mics.values()))

    def _on_meter_tick(self):
        if self._mic is None or not self._mic.delivering:
            return
        if (self._state == "idle" and not self.record_btn.isEnabled()
                and self._mic_ready()):
            self.record_btn.setEnabled(True)
            self.record_btn.setToolTip("")
        peak = self._mic.take_peak()
        shown = self._meter_shown
        if shown is not None:
            shown -= METER_FALL_DB
        if peak is not None and (shown is None or peak > shown):
            shown = peak
        self._meter_shown = shown
        self.meter_bar.set_level(shown)
        if shown is None:
            return
        # The status panel's "weak / muted?" line. A quiet room is about -88.
        self.meter_value.setText("No signal - muted?" if shown <= -100
                                 else f"{round(shown)} dBFS")

    def _shared_mic(self, device):
        """The open mic, if it is this one and running, for a recorder to
        attach to. Otherwise closed, so the recorder can open its own."""
        if self._mic is not None and self._mic.device_index == device:
            if self._mic.isRunning():
                return self._mic
            self._close_main_mic()
            return None
        mic = self._extra_mics.get(device)
        if mic is not None and mic.isRunning():
            return mic
        if mic is not None:
            self._stop_mic(self._extra_mics.pop(device))
        return None

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_mic()

    def hideEvent(self, event):
        # A recording in progress is stopped by stop_worker, which closes the
        # mic after it; closing first would starve the recorder.
        if self.worker is None:
            self._close_mic()
        super().hideEvent(event)

    def release_mics(self):
        """Leaving ends the take, so unlock the Audio menu now."""
        self._session_mics = None
        if audio_devices.mics_locked:
            audio_devices.lock_mics(False)
            self.app_state.audio_devices_changed.emit()

    def _reset(self, take):
        self.stop_playback()
        self._take_wav = take
        self._take_srt = self._srt_for(take) if take else None
        self._pending_action = None
        self._exit_after_apply = False
        self._session_mics = None
        self._extra_takes = {}
        self._extra_appends = []
        self._awaiting_extras = False
        self.refresh_mics()
        if take:
            self.history.bind(take)
        else:
            self.history.clear()
        self.name_input.setEnabled(take is None and self._new_mode)
        for w in (self.v_time, self.v_quality, self.v_dbfs, self.v_noise,
                  self.v_snr, self.v_detected, self.v_sounds, self.v_quantity,
                  self.v_type):
            w.setText("-")
        self._live_sounds = 0
        self._was_detected = False
        if take:
            self.editor.open(take, self._take_srt, self._label)
            self._bind_review_detection()
            self._show_take_summary()
            self._set_state("review")
            self.hint.setText("")
        else:
            self.editor.clear()
            self.detection.clear()
            self.waveform.clear_display()
            self.level_lane.clear()
            self._set_state("idle")
            self.hint.setText("")

    def _srt_for(self, wav_path):
        if not wav_path:
            return None
        for rec in self.app_state.get_recordings_for_label(self._label):
            if rec["wav_path"] == wav_path:
                return rec["srt_path"]
        return None

    # ---- state ---------------------------------------------------------

    # state -> (primary text, primary color, indicator text, indicator color,
    #           live trace color)
    # None resolves to the theme's dim text; the rest are state colors, not
    # text tiers, so they stay literal.
    _STATES = {
        "idle":      ("Record", "#c0463f", "● Ready",     None,      (90, 230, 150)),
        "recording": ("Pause",  None,      "● Recording", "#e0534f", (224, 83, 79)),
        # Red like Record: it records. Green is Finish's.
        "review":    ("Resume", "#c0463f", "● Paused",   "#e0b020", (224, 176, 32)),
    }

    # Record and Resume paint their own red/green fill, so their icon is white
    # rather than a theme text colour.
    _STATE_ICONS = {"idle": icons.record, "recording": icons.pause,
                    "review": icons.record}

    # Three tiers, because most waits are too short to read. A wired mic
    # clears the first in ~300 ms; Bluetooth takes 1.4-3 s and gets the words.
    #
    #   at once    grey veil, no words. Text that flashes past unread is
    #              worse than none.
    #   MIC_WORDS  the veil gets words, button and indicator follow.
    #   MIC_SLOW   not a slow mic, an absent one. Says so, keeps waiting.
    #
    # Grey until the last tier: a Bluetooth mic taking two seconds is how that
    # hardware works, not a fault.
    MIC_WORDS_MS = 700
    MIC_SLOW_MS = 5000
    _WAITING = ("Waiting for mic…", "text_dim")
    _WAITING_SLOW = ("Still waiting for the mic\n"
                     "check it is switched on and connected", "bad")

    def _focus_inside(self):
        focus = QApplication.focusWidget()
        return focus is self or (focus is not None and self.isAncestorOf(focus))

    def _keep_focus(self, had_focus):
        """Hiding a focused control (the mic picker at Record, the Detection
        panel at Resume) hands focus to the next one in the window: the
        toolbar's Home button, which the next Space then pressed. Back to the
        view, where Space is pause and play."""
        if had_focus and not self._focus_inside():
            self.setFocus()

    def _set_state(self, state):
        had_focus = self._focus_inside()
        self._state = state
        # Waveform, spectrogram and normalize only apply to a take.
        self.view_bar.sync()
        self._sync_mic_area()
        text, color, ind_text, ind_color, trace = self._STATES[state]
        icon = self._STATE_ICONS[state]
        # Recording is asked for on click and granted whenever the mic gets
        # round to it. Until then the graph is veiled; only once the wait is
        # worth reading about do the button and the indicator say so too.
        if state == "recording" and not self._stream_live:
            if self._wait_tier >= 2:
                # No fill: an unfilled button among two filled ones already
                # reads as "not the live one", without claiming a fault. It
                # says what a click does: nothing has been kept yet, so Pause
                # here is a cancel, and the way out of a mic that never comes.
                text, color, icon = "Cancel", None, icons.stop
                ind_text, ind_color = "● Waiting for mic", None
                self.waveform.show_message(*self._waiting_message)
            else:
                self.waveform.show_veil()
        else:
            self.waveform.clear_message()
        ind_color = ind_color or theme.colors()["text_dim"]
        self.record_btn.setText(text)
        if state == "idle":
            # Gate before the click: the mic is open from arrival, so Record
            # can only wait on it. Enabled by _on_meter_tick once it delivers.
            ready = self._mic_ready()
            self.record_btn.setEnabled(ready)
            self.record_btn.setToolTip("" if ready else "Waiting for the mic")
        self.record_btn.setIcon(icon(colour="#ffffff" if color else None))
        # :disabled too, or a gated Record (waiting for the mic) paints exactly
        # like a live one.
        t = theme.colors()
        self.record_btn.setStyleSheet(
            (f"QPushButton {{ background-color: {color}; color: #ffffff; "
             f"font-weight: bold; border: none; }}"
             f" QPushButton:hover {{ background-color: {color}; }} "
             f" QPushButton:disabled {{ background-color: {t['disabled_bg']}; "
             f"color: {t['disabled_text']}; }} "
             + theme.padding_and_focus_ring("QPushButton", padding="6px 16px")) if color else "")
        self.state_label.setText(ind_text)
        self.state_label.setStyleSheet(f"color: {ind_color}; font-weight: bold;")
        self.saved_label.setVisible(state == "review" and self._take_wav is not None)
        self.saved_label.setToolTip(
            f"Saved to {self._label} as you record. Back and Finish both keep it."
            if self._label else "")
        self.waveform.set_trace_color(trace)

        recording = state == "recording"
        reviewing = state == "review"
        self.live.setVisible(not reviewing)
        self.editor.setVisible(reviewing)
        self.editor.toolbar.setVisible(reviewing)
        self.detection.setVisible(reviewing)
        # Both need a take. Finish waits for Pause: leaving mid-recording was
        # a stop and an exit in one click.
        has_take = self._take_wav is not None
        self.start_over_btn.setVisible(has_take)
        self.start_over_btn.setEnabled(reviewing)
        self.finish_btn.setVisible(has_take)
        self.finish_btn.setEnabled(not recording)
        components.set_primary(self.finish_btn, True)
        self.finish_btn.setIcon(icons.check(colour=theme.colors()["accent_text"]))
        self.finish_btn.setToolTip(
            "Pause first" if recording
            else "Done - the take is already saved to the sound")
        if reviewing:
            self.editor.refresh_history_buttons()
        if recording:
            self.name_input.setEnabled(False)
        self._keep_focus(had_focus)
        self.keybindings_changed.emit()

    # ---- review view toggles + keybindings ----------------------------

    def hint_text(self, text):
        self.hint.setText(text)

    def _add_view_options(self):
        """Waveform, spectrogram and normalize need a take; detection and
        levels act on whichever pane is showing, live or the take."""
        m, ed = self.view_bar, self.editor
        reviewing = lambda: self._state == "review"
        # The take's own options are hidden while recording, not greyed: the
        # live view has nothing they could switch to.
        m.add_choice([("Waveform", "S", GRAPH_DISPLAY_WAVEFORM),
                      ("Spectrogram", "S", GRAPH_DISPLAY_SPECTROGRAM)],
                     ed.graph_display, ed.set_graph_display, reviewing,
                     shown=reviewing)
        m.add_toggle("Normalize", "N", ed.normalized, ed.toggle_normalize,
                     lambda: ed.graph_display() == GRAPH_DISPLAY_WAVEFORM,
                     shown=reviewing)
        m.add_toggle("Detection", "D",
                     self.waveform.detection_visible, self._toggle_detection,
                     shown=reviewing)
        # D and L still work while recording; only the checkboxes wait.
        m.add_toggle("Levels", "L",
                     lambda: ed.levels_visible() if reviewing() else self.live.lane_visible(),
                     self._toggle_levels, shown=reviewing)

    def _synced(self, slot):
        """A key that changes the view, then the view bar showing it."""
        def run():
            result = slot()
            self.view_bar.sync()
            return result if result is not None else True
        return run

    def _toggle_detection(self):
        """One setting for both panes, so Pause doesn't bring it back."""
        visible = not self.waveform.detection_visible()
        self.waveform.set_detection_visible(visible)
        self.editor.set_regions_visible(visible)

    def _toggle_levels(self):
        """One key, whichever lane is on screen: the live one while recording,
        the take's while reviewing."""
        if self._state == "review":
            self.editor.toggle_levels()
        else:
            self.live.toggle_lane()

    def _on_editor_edited(self):
        """The editor rewrote the take's files. Re-resolve the srt so a later
        resume appends onto the right one."""
        self.app_state.recordings_changed.emit()
        self._take_srt = self._srt_for(self._take_wav)
        self._show_take_summary()

    def keybinding_hint(self):
        if self._state == "recording":
            return "Space / R  pause and review  ·  D detection  ·  L levels"
        if self._state == "review":
            return "R resume recording  ·  " + self.editor.keybinding_hint()
        return "R (or Record) to start  ·  name the sound first for a new one"

    # ---- recording lifecycle ------------------------------------------

    def _resolve_label(self):
        if self._new_mode and self._take_wav is None:
            try:
                label = library_ops.sanitize_name(self.name_input.text(),
                                                  kind="sound name")
            except library_ops.LibraryOpError as exc:
                QMessageBox.warning(self, "Name needed", str(exc))
                return None
            if not library_ops.sound_exists(label):
                try:
                    self.app_state.create_sound(label)
                except library_ops.LibraryOpError as exc:
                    QMessageBox.warning(self, "Couldn't create sound", str(exc))
                    return None
            return label
        return self._label

    def _busy(self):
        """A cut, a stitch or a re-detect is still rewriting the take."""
        # Extras still finalizing after the main mic is in count too
        return bool(self._seg_worker or self._extra_seg_workers
                    or (self.worker is None and self._extra_workers)) \
            or self.editor.is_busy() or self.detection.is_busy()

    def _on_primary(self):
        if self._busy():
            return
        if self._state == "idle" and not self._mic_ready():
            return      # R before the mic has delivered; the button says so
        if self._state == "idle" and self._extra_workers:
            return      # a cancelled segment's extras, gone in a moment
        if self._state in ("idle", "review"):
            self._start_segment()
        elif self._state == "recording":
            self._pause()

    def _seed_or_clear_live(self):
        """Resuming an existing take shows that take in the live view so the new
        audio visibly continues it; a brand-new take starts from a blank trace."""
        if self._take_wav is None:
            self.waveform.clear_display()
            return
        try:
            # The editor already decoded the take for its audio graph; reuse that
            # rather than reading the wav a second time.
            samples, sr = self.editor.audio_graph.playback_audio()
            if samples is None or not sr:
                self.waveform.clear_display()
                return
            ints = np.clip(np.asarray(samples) * 32768.0, -32768, 32767).astype(np.int16)
            if sr != RATE:   # match the recorder's rate so the splice lines up
                n_out = max(1, int(len(ints) * RATE / sr))
                ints = np.interp(np.linspace(0, len(ints), n_out, endpoint=False),
                                 np.arange(len(ints)), ints.astype(np.float32)).astype(np.int16)
            self.waveform.seed_live(ints, RATE)
        except Exception:
            self.waveform.clear_display()

    def _start_segment(self):
        label = self._resolve_label()
        if not label:
            return
        self._label = label
        if self._session_mics is None:
            self._session_mics = audio_devices.recording_mics()
            self.refresh_mics()
        mic, extras = self._session_mics
        # The Settings default, as on the CLI. Judged once there are blue
        # bands, in the Detection panel. A resumed segment detects like the
        # take it joins, which may have been re-applied with another since.
        strategy = ((self._take_wav and library_ops.take_strategy(self._take_wav))
                    or default_strategy())

        self.stop_playback()
        self._seed_or_clear_live()
        # Continue the take's time axis, so a resumed segment's levels line up
        # with the trace seeded above them instead of restarting at zero.
        self.level_lane.begin_live(self.waveform.total_seconds())
        min_dbfs, duration_type = self._take_threshold()
        self._show_live_threshold(min_dbfs)
        self._learning_level = min_dbfs is None

        # one timestamp for all mics: their files read as one take
        time_string = self._free_time_string(label, [mic, *extras])
        self.worker = AudioWorker(label, mic, strategy, time_string, min_dbfs,
                                  duration_type=duration_type,
                                  source=self._shared_mic(mic))
        self._extras_discarded = False
        self._extras_failed = []
        self._extra_appends = []
        self._main_settled = False
        self._resuming = self._take_wav is not None
        self._was_detected = False
        self._peak_dbfs = None
        self.worker.frame_recorded.connect(self.waveform.append_live_data)
        self.worker.frame_recorded.connect(self._count_sound)
        self.worker.frame_level.connect(self._on_frame_level)
        self.worker.status_updated.connect(self._on_status)
        self.worker.stream_ready.connect(self._on_stream_ready)
        self.worker.recording_finished.connect(self._on_segment_finished)
        self.worker.failed.connect(self._on_primary_failed)
        self.worker.start()

        # extra mics record headless; the primary drives the live view
        for extra in extras:
            w = AudioWorker(label, extra, strategy, time_string, min_dbfs,
                            duration_type=duration_type,
                            source=self._shared_mic(extra))
            w.recording_finished.connect(
                lambda wav, srt, m=extra, wk=w:
                    self._on_extra_segment_finished(m, wk, wav, srt))
            w.failed.connect(lambda message, wk=w: self._on_extra_failed(wk, message))
            self._extra_workers.append(w)
            w.start()

        # "recording" is the right state - Pause has to work through the wait -
        # but the take has not started until the mic delivers, so the graph is
        # veiled until it does. Wordless, and so is the hint: on a wired mic
        # this whole tier is over in 300 ms.
        self._stream_live = False
        self._wait_tier = 1
        self._waiting = self._WAITING
        self._set_state("recording")
        self.hint.setText("")
        self._mic_words_timer.start(self.MIC_WORDS_MS)
        self._mic_slow_timer.start(self.MIC_SLOW_MS)

    def _free_time_string(self, label, mics):
        """Now, or later if a file already has it. A Resume within the second
        the take began would otherwise reopen the take itself and empty it."""
        t = int(time.time())
        while any(os.path.exists(os.path.join(library_ops.source_dir(label),
                                              f"mici_{m}__{t}.wav")) for m in mics):
            t += 1
        return str(t)

    def _take_threshold(self):
        """``(min_dbfs, duration_type)`` set on the take being resumed, or
        ``(None, None)``: a new take, or one left automatic. A resumed segment
        is detected the way the take it joins already is."""
        if self._take_wav and has_manual_override(self._take_wav):
            return read_override(self._take_wav)
        return None, None

    def _show_live_threshold(self, value):
        """Automatic: hidden until detection settles, then follows it. Set:
        fixed at that value from the first frame."""
        self._live_threshold = value
        if value is None:
            self.level_lane.set_mode("auto")
            self.level_lane.set_line_visible(False)
        else:
            self.level_lane.set_mode("manual")
            self.level_lane.set_threshold(value)
            self.level_lane.set_line_visible(True)

    def _pause(self):
        self._stop_segment("pause")

    def _on_done(self):
        if self.editor.is_busy() or self.detection.is_busy():
            return      # don't leave while a cut is still being written
        if self._state == "recording":
            self._stop_segment("done")
        elif self._settle_pending():
            self._leave()

    def _on_start_over(self):
        if self._state != "review" or not self._take_wav or self._busy():
            return
        self.stop_playback()
        name = library_ops.recording_base(self._take_wav)
        extra_note = (f" (including {len(self._extra_takes)} extra mic "
                      f"file(s))" if self._extra_takes else "")
        if not confirm_destructive(
                self, title="Start over?",
                body=f"This deletes the current take “{name}”{extra_note} and "
                     f"everything recorded into it, so you can record it again.",
                confirm_label="Delete take"):
            return
        try:
            library_ops.delete_recording(self._take_wav)
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Couldn't delete the take", str(exc))
            return
        for take in self._extra_takes.values():
            try:
                library_ops.delete_recording(take["wav"])
            except library_ops.LibraryOpError:
                pass
        self.history.clear()
        self.app_state.recordings_changed.emit()
        self._reset(take=None)
        self.hint.setText("Take deleted - record again when you're ready.")

    def _stop_segment(self, action):
        if not self.worker or self._pending_action == "done":
            return      # leaving already; a Space now would strand the leave
        # Stopping mid-wait is a cancel: no frame ever arrived, so the worker
        # deletes its own empty wav and there is nothing left to say.
        self._stop_wait_timers()
        self._wait_tier = 0
        self.waveform.clear_message()
        self._pending_action = action
        had_focus = self._focus_inside()   # disabling a focused button moves it too
        self.record_btn.setEnabled(False)
        self.finish_btn.setEnabled(False)
        self._keep_focus(had_focus)
        self.hint.setText("Finalizing…")
        self.worker.request_stop()
        for w in self._extra_workers:
            w.request_stop()

    def _on_segment_finished(self, seg_wav, seg_srt):
        # Emitted as run()'s last line, so the thread may still be running:
        # deleting a running QThread aborts the process.
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.wait()
            worker.deleteLater()
        if self._pending_action is None:
            # Nobody stopped it: the recorder hit an error. The extras would
            # record on, and review waits for them.
            for w in self._extra_workers:
                w.request_stop()
        # Stopped before the mic delivered: the worker deleted its own empty
        # wav. Binding the take to a path that is not there takes the editor
        # down with it. Reachable now that a take waits for the mic.
        if not os.path.isfile(seg_wav):
            self._drop_extras()
            self._on_empty_segment()
            return
        if self._take_wav is None:
            # First segment becomes the take.
            self._take_wav = seg_wav
            self._take_srt = seg_srt
            self.history.bind(seg_wav)
            self.app_state.recordings_changed.emit()
            self._settle_main()
            self._after_segment()
        else:
            # Append this segment onto the existing take, then re-detect.
            # Checkpoint first so the resume can be undone.
            self.history.checkpoint()
            self.hint.setText("Stitching the take together…")
            self._seg_worker = AppendWorker(self._take_wav, seg_wav, self._label)
            self._seg_worker.finished_ok.connect(
                lambda srt, src=seg_wav: self._on_appended(src, srt))
            self._seg_worker.failed.connect(
                lambda msg, grown, src=seg_wav: self._on_append_failed(msg, grown, src))
            self._seg_worker.start()
            self._settle_main()

    def _drop_extras(self):
        """The main mic has nothing this segment, so nothing for the extras to
        line up with, and no checkpoint to undo them by: theirs go too."""
        self._extras_discarded = True
        for seg in self._extra_appends:
            self._extra_seg_workers.remove(seg)
            try:
                library_ops.delete_recording(seg.source_wav)
            except library_ops.LibraryOpError:
                pass
            seg.deleteLater()
        self._extra_appends = []
        self._main_settled = True

    def _settle_main(self):
        """The main mic's segment is in, and checkpointed if it joins a take:
        the extras may rewrite their files now."""
        self._main_settled = True
        appends, self._extra_appends = self._extra_appends, []
        for seg in appends:
            seg.start()

    def _on_primary_failed(self, message):
        """The mic would not open, so nothing was recorded. Back to where we
        were, and with no take yet, free to pick another mic."""
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.wait()
            worker.deleteLater()
        self._drop_extras()
        for w in self._extra_workers:
            w.request_stop()
        self._stop_wait_timers()
        self._wait_tier = 0
        self.waveform.clear_message()
        if self._take_wav is not None:
            self._after_hint = message   # _after_segment may wait for the extras
            self._after_segment()
        elif self._pending_action == "done":
            self._pending_action = None
            self._leave()       # Back or a tab was waiting: nothing to keep
            return
        else:
            self._pending_action = None
            # As _on_empty_segment: an extra that caught something has no take
            for take in self._extra_takes.values():
                try:
                    library_ops.delete_recording(take["wav"])
                except library_ops.LibraryOpError:
                    pass
            self._extra_takes = {}
            self.record_btn.setEnabled(True)
            self.finish_btn.setEnabled(True)
            self._session_mics = None
            self.refresh_mics()
            self.name_input.setEnabled(self._new_mode)
            self._set_state("idle")
        self.hint.setText(message)

    def _on_extra_failed(self, worker, message):
        """The take goes on without this mic."""
        if worker in self._extra_workers:
            self._extra_workers.remove(worker)
        worker.wait()
        worker.deleteLater()
        self._extras_done()
        if self._extras_discarded:
            return
        self._extras_failed.append(message)
        if self._stream_live:
            self.hint.setText(self._recording_hint())

    def _on_empty_segment(self):
        """The segment captured nothing. Any existing take is untouched, so
        this is only ever a return to where we already were."""
        if self._take_wav is not None:
            self._after_segment()
            return
        action, self._pending_action = self._pending_action, None
        self.record_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)
        # An extra mic may have caught something; with no main take it
        # belongs to nothing, and the next take would stitch onto it.
        self._extras_discarded = True
        for take in self._extra_takes.values():
            try:
                library_ops.delete_recording(take["wav"])
            except library_ops.LibraryOpError:
                pass
        self._extra_takes = {}
        if action == "done":
            self._leave()
            return
        # Back to idle with no take, so the name is editable again. Starting a
        # segment locks it, and only _reset ever unlocked it. The mics too.
        self.name_input.setEnabled(self._new_mode)
        self._session_mics = None
        self._set_state("idle")
        self.refresh_mics()
        self.hint.setText("Nothing recorded, the mic had not started yet.")

    # ---- extra-mic takes (headless mirrors of the primary flow) ---------

    def _on_extra_segment_finished(self, mic, worker, seg_wav, seg_srt):
        if worker in self._extra_workers:
            self._extra_workers.remove(worker)
        worker.wait()
        worker.deleteLater()
        self._take_extra_segment(mic, seg_wav, seg_srt)
        self._extras_done()

    def _take_extra_segment(self, mic, seg_wav, seg_srt):
        if not os.path.isfile(seg_wav):
            return
        if self._extras_discarded:
            try:
                library_ops.delete_recording(seg_wav)
            except library_ops.LibraryOpError:
                pass
            return
        take = self._extra_takes.get(mic)
        if take is None and self._resuming:
            # Missed the take's start: alone it would begin mid-take and sit
            # outside its group
            try:
                library_ops.delete_recording(seg_wav)
            except library_ops.LibraryOpError:
                pass
            return
        if take is None:
            self._extra_takes[mic] = {"wav": seg_wav, "srt": seg_srt}
            self.app_state.recordings_changed.emit()
            return
        seg = AppendWorker(take["wav"], seg_wav, self._label)
        self._extra_seg_workers.append(seg)
        seg.finished_ok.connect(
            lambda srt, s=seg, m=mic, src=seg_wav:
                self._on_extra_appended(s, m, src, srt))
        # on failure the segment stays as its own recording, same as primary
        seg.failed.connect(lambda _msg, grown, s=seg, src=seg_wav:
                           self._on_extra_append_failed(s, grown, src))
        if self._main_settled:
            seg.start()
        else:
            self._extra_appends.append(seg)

    def _on_extra_appended(self, seg, mic, source_wav, srt_path):
        self._finish_extra_seg_worker(seg)
        try:
            library_ops.delete_recording(source_wav)
        except library_ops.LibraryOpError:
            pass
        if mic in self._extra_takes:
            self._extra_takes[mic]["srt"] = srt_path
        self.app_state.recordings_changed.emit()

    def _on_extra_append_failed(self, seg, grown, source_wav):
        if grown:   # in the take already, as for the main mic
            try:
                library_ops.delete_recording(source_wav)
            except library_ops.LibraryOpError:
                pass
        self._finish_extra_seg_worker(seg)

    def _finish_extra_seg_worker(self, seg):
        if seg in self._extra_seg_workers:
            self._extra_seg_workers.remove(seg)
        seg.wait()
        seg.deleteLater()
        self._extras_done()

    def _extras_done(self):
        """Review once the last extra mic is in, if it was waiting on them."""
        if self._awaiting_extras and not (self._extra_workers or self._extra_seg_workers):
            self._awaiting_extras = False
            self._after_segment()

    def _finish_seg_worker(self):
        """Tear down a finished Append/Trim thread safely - the worker emits its
        result as the last line of run(), so wait() before dropping the ref to
        avoid deleting a still-running QThread (a hard crash)."""
        w = self._seg_worker
        self._seg_worker = None
        if w is not None:
            w.wait()
            w.deleteLater()

    def _on_appended(self, source_wav, srt_path):
        self._finish_seg_worker()
        try:
            library_ops.delete_recording(source_wav)
        except library_ops.LibraryOpError:
            pass
        self._take_srt = srt_path
        self.app_state.recordings_changed.emit()
        self._after_segment()

    def _on_append_failed(self, msg, grown, source_wav):
        self._finish_seg_worker()
        if grown:
            # The audio is in the take; only re-detection failed. Ctrl+Z
            # still undoes the resume, and the segment is a duplicate now.
            try:
                library_ops.delete_recording(source_wav)
            except library_ops.LibraryOpError:
                pass
            note = "The audio was added, but its detection may be out of date."
        else:
            # The extras may have grown on this checkpoint; Ctrl+Z evens them out.
            if not self._extra_takes:
                self.history.discard_last_checkpoint()
            note = "The last segment was kept as a separate recording."
        self.app_state.recordings_changed.emit()
        QMessageBox.warning(self, "Couldn't stitch the take", f"{msg}\n{note}")
        self._after_segment()

    def _after_segment(self):
        if self._extra_workers or self._extra_seg_workers:
            self._awaiting_extras = True
            return
        action, self._pending_action = self._pending_action, None
        self.record_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)
        if action == "done":
            self._leave()
            return
        self._take_srt = self._srt_for(self._take_wav) or self._take_srt
        self.editor.open(self._take_wav, self._take_srt, self._label)
        self._bind_review_detection()
        self._show_take_summary()
        self._set_state("review")
        self.hint.setText(self._after_hint)
        self._after_hint = ""

    # ---- review: the take is edited through the shared editor ----------

    def stop_playback(self):
        self.editor.stop_playback()

    def _on_space(self):
        if self._state == "recording":
            self._pause()
        elif self._state == "review":
            self.editor.toggle_play()

    # ---- live status ---------------------------------------------------

    def _on_status(self, state):
        now = time.monotonic()
        if now - self._last_status_draw < 0.12:
            return
        self._last_status_draw = now

        # Nothing to draw until calibration engages, and 0 is how it says
        # "not yet".
        # A numpy float once it engages: its comparisons are numpy bools,
        # which Qt's setVisible refuses, and the raise skipped every field below.
        settled = float(state.upper_bound_dBFS_threshold or 0)
        if self._live_threshold is None:
            if settled < 0:
                self.level_lane.set_threshold(settled)
            self.level_lane.set_line_visible(settled < 0)
        if self._learning_level and settled < 0:
            self._learning_level = False
            if self._stream_live:
                self.hint.setText(self._recording_hint())

        self.v_time.setText(ms_to_srt_timestring(state.ms_recorded, False))
        quality, color = _quality_from_snr(state.expected_snr, state.ms_recorded)
        self.v_quality.setText(quality)
        self.v_quality.setStyleSheet(f"color: {color}; font-weight: bold;")
        # Loudest since the last draw, not whichever frame this tick landed on.
        peak, self._peak_dbfs = self._peak_dbfs, None
        if peak is None:
            pass
        elif peak <= -100:
            self.v_dbfs.setText("weak / muted?")
        else:
            self.v_dbfs.setText(f"{round(peak)}")
        self.v_noise.setText(f"{round(state.expected_noise_floor)}")
        self.v_snr.setText(f"{round(state.expected_snr)}")

        if state.labels:
            lab = state.labels[0]
            detected = lab.ms_detected + lab.previous_detected
            self.v_detected.setText(ms_to_srt_timestring(detected, False))
            quantity, pct = get_quantity_rating(detected)
            tail = _toward_next(quantity, pct)
            self.v_quantity.setText(quantity + tail)
            self.v_type.setText((lab.duration_type or "determining…").lower())

    # ---- navigation ----------------------------------------------------

    def _on_back(self):
        if self._busy():
            return      # don't leave while the take is being rewritten
        if self._state == "recording":
            # As Finish: a resumed segment is stitched on before leaving.
            # Dropping the worker would leave it a recording of its own.
            self._stop_segment("done")
            return
        if self._settle_pending():
            self._leave()

    def request_leave(self):
        """Back, from the toolbar's tabs. True if it left or will once the
        take is stitched or the pass lands; False if it stayed."""
        self._on_back()
        return (not self.isVisible() or self._exit_after_apply
                or self._pending_action == "done")

    def _settle_pending(self):
        """Ask about a threshold that was dialled in but never applied.

        True to carry on leaving. False when the answer was Cancel, or when a
        pass is now running and ``_on_detection_finished`` will leave for us.

        Nothing here is held back until a Save, so Apply is the only way the
        change survives the trip - which is exactly why it cannot be dropped in
        silence with its button still lit.
        """
        if not self.detection.has_pending():
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Before you go")
        box.setText(f"Detection is set to {self.detection.pending_summary()} but "
                    f"has not been applied.")
        apply_btn = box.addButton("Apply", QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton("Discard",
                                    QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(apply_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is discard_btn:
            return True
        if clicked is apply_btn:
            self._exit_after_apply = True
            self.detection.apply()
        return False

    def _on_detection_finished(self, ok):
        """A pass ended. Leave if Back or Finish was waiting on it; stay put on
        a failure, where the panel has already said what went wrong."""
        if not self._exit_after_apply:
            return
        self._exit_after_apply = False
        if ok:
            self._leave()

    def _leave(self):
        self._exit_after_apply = False
        self._after_hint = ""
        self.stop_worker()
        self.stop_playback()
        self.history.clear()
        self.detection.clear()   # or a discarded threshold still counts at Quit
        self.done.emit(self._label or "")

    def stop_worker(self):
        changed = False
        if self.worker:
            # Don't let a queued segment-finish run our handler after we've left;
            # the recorder still writes the file, so the take is saved either way.
            try:
                self.worker.recording_finished.disconnect()
            except TypeError:
                pass
            self.worker.request_stop()
            self.worker.wait(2000)
            self._retire(self.worker)
            self.worker = None
            changed = True
        if self._extra_workers:
            changed = True
        for w in self._extra_workers:
            try:
                w.recording_finished.disconnect()
            except TypeError:
                pass
            w.request_stop()
            w.wait(2000)
            # Its handler is gone, so the discard it would have done is here
            if self._extras_discarded and w.isFinished() and os.path.isfile(w.wav_path):
                try:
                    library_ops.delete_recording(w.wav_path)
                except library_ops.LibraryOpError:
                    pass
            self._retire(w)
        self._extra_workers = []
        self._close_mic()
        if changed:
            self.app_state.recordings_changed.emit()

    def shutdown(self):
        """Quitting: the recorder writes its srt, and every thread ends
        before the process does."""
        self.stop_worker()
        for w in list(self._retiring):
            w.wait()

    def _retire(self, worker):
        """Drop a worker that may outlast its wait: a long take can take more
        than 2 s to finalize, and deleting a running QThread aborts the process."""
        if worker.isFinished():
            worker.deleteLater()
            return
        self._retiring.append(worker)
        worker.finished.connect(lambda w=worker: self._on_retired(w))

    def _on_retired(self, worker):
        if worker in self._retiring:
            self._retiring.remove(worker)
            worker.deleteLater()

    def refresh_theme(self):
        self.editor.refresh_theme()
        self.detection.refresh_theme()
        self.waveform.refresh_theme()
        self.view_bar.refresh_theme()
        self.start_over_btn.setIcon(icons.restart())
        self.saved_label.setStyleSheet(f"color: {theme.colors()['ok']};")
        components.refresh_primary(self.finish_btn)
        self._set_state(self._state)
