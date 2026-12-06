import os
import time
import numpy as np
import sounddevice as sd
from queue import Queue
from PyQt6.QtCore import QThread, pyqtSignal
from config.config import (
    RATE, CHANNELS, RECORD_SECONDS, SLIDING_WINDOW_AMOUNT, MS_PER_FRAME,
    INPUT_DEVICE_INDEX, THRESHOLD_DETECTION
)
from gui.services import library_ops
from lib.stream_processing import CURRENT_DETECTION_STRATEGY
from lib.audio_input import open_input_stream
from lib.recordings import create_recording_paths, delete_recording
from lib.typing import DetectionLabel, DetectionState
from lib.stream_recorder import StreamRecorder
from lib.stream_warmup import StreamWarmup
from gui.workers.mic_stream import SharedStream


class AudioWorker(QThread):
    frame_recorded = pyqtSignal(bytes, bool)  # raw frame, detected-as-sound?
    frame_level = pyqtSignal(float, float)    # seconds recorded, this frame's dBFS
    status_updated = pyqtSignal(object)  # DetectionState
    recording_finished = pyqtSignal(str, str)  # wav_path, srt_path
    # The mic is delivering and the take has begun. Seconds late on a
    # Bluetooth headset (lib/stream_warmup.py).
    stream_ready = pyqtSignal()
    # The mic would not open, so nothing was recorded or written. Instead of
    # recording_finished.
    failed = pyqtSignal(str)

    # Automatic = the override not naming our label. Not its value: a matching
    # entry marks the label overridden even at -96, and an overridden label only
    # gets the settled floor, which is 0 until calibration engages. An
    # always-present -96 entry detected nothing at all, 475 frames to 0.
    OFF = ""

    def __init__(self, label, mic_index=None, strategy=None, time_string=None,
                 min_dbfs=None, duration_type=None, source=None, parent=None):
        super().__init__(parent)
        # An open MicStream on this mic to record from, already warmed up, or
        # None to open one here.
        self.source = source
        self.label = label
        self.mic_index = mic_index if mic_index is not None else INPUT_DEVICE_INDEX
        self.strategy = strategy or CURRENT_DETECTION_STRATEGY
        # shared across simultaneous multi-mic workers so files group as one take
        self.time_string = time_string or str(int(time.time()))
        # Manual threshold in dBFS, or None. determine_detection_state applies
        # override_labels every frame, so this is a value, not a second path.
        self._min_dbfs = min_dbfs
        self._detection_labels = []
        self._override = DetectionLabel(self.OFF, 0, 0, duration_type or "", 0,
                                        -96.0, 0, 0, 0)
        if min_dbfs is not None:
            self._apply_override(min_dbfs)
        self._stop_requested = False
        self._pause_requested = False
        self._clear_requested = False
        self._announced_ready = False
        self._clear_seconds = 3.0
        self.recorder = None
        self.wav_path = ""
        self.srt_path = ""

    def run(self):
        try:
            self.wav_path, self.srt_path = create_recording_paths(
                self.label, self.mic_index, self.time_string)
        except OSError as exc:
            self.failed.emit(f"Couldn't create the recording ({exc.strerror or exc}).")
            return

        ms_per_frame = MS_PER_FRAME
        detection_labels = [DetectionLabel(self.label, 0, 0, "", 0, 0, 0, 0, 0)]
        self._detection_labels = detection_labels
        detection_state = DetectionState(
            self.strategy, "recording", ms_per_frame, 0, True,
            0, 0, 0, 0, detection_labels, [self._override], []
        )

        audio_queue = Queue(maxsize=0)

        def callback(indata, frames, time_info, status):
            audio_queue.put(indata.tobytes())

        # Resolve the mic's name now, while the stream is being opened on it.
        # Device indices shift when hardware changes (see audio_devices.py), so
        # mici_<n> in the filename cannot be turned back into a name later.
        try:
            mic_name = sd.query_devices(self.mic_index).get("name", "")
        except Exception:
            mic_name = ""

        if self.source is not None:
            # Warmed up by the source, and attach/detach never renegotiates.
            stream = SharedStream(self.source, audio_queue)
            warmup = StreamWarmup(seconds=0)
        else:
            try:
                stream = open_input_stream(self.mic_index,
                    rate=RATE, channels=CHANNELS, record_seconds=RECORD_SECONDS,
                    sliding_window_amount=SLIDING_WINDOW_AMOUNT, callback=callback)
            except Exception as exc:
                # PortAudio's reason, without "Error opening InputStream: ". An
                # output-only device gives "Invalid number of channels"
                reason = str(exc.args[0] if exc.args else exc).split(": ")[-1]
                self.failed.emit(f"Couldn't open {mic_name or f'mic {self.mic_index}'} ({reason}).")
                return
            warmup = StreamWarmup()

        try:
            self.recorder = StreamRecorder(stream, self.wav_path, self.srt_path, detection_state)
            stream.start()
        except Exception as exc:
            # Opened but won't run, e.g. the device went away in between
            try:
                stream.close()
            except Exception:
                pass
            delete_recording(self.wav_path)
            self.failed.emit(f"Couldn't start {mic_name or f'mic {self.mic_index}'} ({exc}).")
            return

        try:
            while not self._stop_requested:
                while not audio_queue.empty() and not self._stop_requested:
                    frame = audio_queue.get()
                    # The take starts at the first frame the mic can be
                    # believed on.
                    if warmup.hold():
                        continue
                    if not self._announced_ready:
                        self._announced_ready = True
                        self.stream_ready.emit()
                    self.recorder.add_audio_frame(frame)
                    frames = self.recorder.detection_frames
                    detected = bool(frames[-1].positive) if frames else False
                    self.frame_recorded.emit(frame, detected)
                    # Off the frame itself: latest_dBFS only refreshes with the
                    # noise floor, every 15 frames, so a pop usually missed it.
                    # power is 0 on frame 1, which has no window behind it.
                    if frames and frames[-1].power:
                        self.frame_level.emit(
                            detection_state.ms_recorded / 1000.0,
                            float(frames[-1].dBFS))
                    self.status_updated.emit(self.recorder.get_detection_state())

                # Both paths restart the stream, which renegotiates a
                # Bluetooth link, so the gate goes back up.
                if self._clear_requested:
                    self._clear_requested = False
                    self.recorder.clear(self._clear_seconds)
                    self.recorder.resume()
                    warmup.restart()

                if self._pause_requested:
                    self.recorder.pause()
                    while self._pause_requested and not self._stop_requested:
                        while not audio_queue.empty():
                            audio_queue.get()
                        time.sleep(0.05)
                    if not self._stop_requested:
                        self.recorder.resume()
                        warmup.restart()

                time.sleep(0.001)
        except Exception as e:
            print(f"AudioWorker error: {e}")
        finally:
            # Whatever happens, recording_finished goes out: the screen waits on it
            try:
                self.recorder.stop()
            except Exception as e:
                print(f"AudioWorker error: {e}")
            if not os.path.exists(self.wav_path):
                # Nothing recorded: the recorder drops the wav but still writes
                # its srt and thresholds, which would be orphans
                try:
                    delete_recording(self.wav_path)
                except OSError:
                    pass
            self._write_metadata(mic_name)
            self.recording_finished.emit(self.wav_path, self.srt_path)

    def _write_metadata(self, mic_name):
        """What this take was recorded with, and what it re-detects with from
        now on, so a later change in Settings never moves it. Skipped for an
        empty take, whose wav the recorder already deleted."""
        if not os.path.exists(self.wav_path):
            return
        try:
            library_ops.write_metadata(
                self.wav_path, mic_index=self.mic_index, mic_name=mic_name,
                sample_rate=RATE, strategy=self.strategy,
                threshold_detection=THRESHOLD_DETECTION)
        except OSError:
            pass

    def set_threshold(self, min_dbfs):
        """Change the detection threshold mid-take. ``None`` restores automatic.

        Called from the UI thread mid-run. No lock: every write is one attribute
        assignment, so a drag lands at worst a frame late. The list is never
        resized, because the worker iterates it.
        """
        self._min_dbfs = min_dbfs
        if min_dbfs is None:
            self._override.label = self.OFF
            # determine_detection_state only ever sets `overridden`. Clearing it
            # is what hands the per-sound dynamic threshold back.
            for label in self._detection_labels:
                label.overridden = False
            return
        self._apply_override(min_dbfs)

    def _apply_override(self, min_dbfs):
        value = float(min_dbfs)
        self._override.min_dBFS = value
        self._override.min_secondary_dBFS = value
        self._override.label = self.label

    def request_stop(self):
        self._stop_requested = True

    def request_pause(self):
        self._pause_requested = not self._pause_requested

    def request_clear(self, seconds=3.0):
        self._clear_seconds = float(seconds)
        self._clear_requested = True
