"""The record screen's one open mic.

Opened once on entering the screen and shared: the level meter reads it, and
each segment's recorder attaches to it (``SharedStream``) instead of opening its
own. A Bluetooth headset renegotiates its link on every open and delivers
nothing for 1.4 to 3 s, so opening per segment meant that wait at Record and
again at every Resume. Now it is paid once, on arrival.

Same stream as the recorder would open (``open_input_stream``), warm-up dropped
here once (``StreamWarmup``), level by ``determine_dBFS`` so it matches the
levels lane. Opened and closed on its own thread, like ``AudioWorker``. The host
closes it before a rescan: PortAudio is undefined with a stream open across one.
"""
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from config.config import RATE, CHANNELS, RECORD_SECONDS, SLIDING_WINDOW_AMOUNT
from lib.audio_input import open_input_stream
from lib.signal_processing import determine_dBFS
from lib.stream_warmup import StreamWarmup


class MicStream(QThread):
    failed = pyqtSignal(str)    # the mic would not open

    def __init__(self, device_index, parent=None):
        super().__init__(parent)
        self.device_index = device_index
        self.delivering = False
        self._peak = None
        self._consumer = None   # a recorder's queue, while one is attached
        self._stop = False

    def run(self):
        warmup = StreamWarmup()

        def callback(indata, frames, time_info, status):
            if warmup.hold():
                return
            self.delivering = True
            consumer = self._consumer
            if consumer is not None:
                consumer.put(indata.tobytes())
            level = determine_dBFS(np.ascontiguousarray(indata).reshape(-1))
            self._peak = level if self._peak is None else max(self._peak, level)

        try:
            stream = open_input_stream(
                self.device_index, rate=RATE, channels=CHANNELS,
                record_seconds=RECORD_SECONDS,
                sliding_window_amount=SLIDING_WINDOW_AMOUNT, callback=callback)
        except Exception as exc:
            self.failed.emit(str(exc.args[0] if exc.args else exc).split(": ")[-1])
            return
        try:
            stream.start()
        except Exception as exc:
            stream.close()
            self.failed.emit(str(exc.args[0] if exc.args else exc).split(": ")[-1])
            return
        try:
            while not self._stop:
                self.msleep(20)
        finally:
            self._consumer = None
            stream.stop()
            stream.close()

    def take_peak(self):
        """Loudest block since the last call, or None if none arrived."""
        peak, self._peak = self._peak, None
        return peak

    def attach(self, queue):
        self._consumer = queue

    def detach(self, queue):
        """Only its own: an old recorder finishing late must not cut off the
        one attached since."""
        if self._consumer is queue:
            self._consumer = None

    def request_stop(self):
        self._stop = True


class SharedStream:
    """What ``StreamRecorder`` calls a stream, over a ``MicStream``: start and
    stop attach and detach its queue, close only detaches. The mic stays open
    for the next segment."""

    def __init__(self, mic, queue):
        self._mic = mic
        self._queue = queue

    def start(self):
        self._mic.attach(self._queue)

    def stop(self):
        self._mic.detach(self._queue)

    def close(self):
        self._mic.detach(self._queue)
