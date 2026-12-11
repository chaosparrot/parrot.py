"""Recorded sounds: their labels, recordings and detected time, and the
file edits that create, rename, move and delete them."""
import locale
import os
import re
import shutil
from datetime import datetime
from typing import List
from config.config import RECORDINGS_FOLDER, MS_PER_FRAME, BACKGROUND_LABEL
from lib.srt import get_srt_paths, get_srt_path_for_wav, count_label_ms_in_srt

def get_label_dir(label):
    return os.path.join(RECORDINGS_FOLDER, label)

# Example: -> ["hiss", "pop", ...]
def get_labels():
    if not os.path.isdir(RECORDINGS_FOLDER):
        return []
    return [entry for entry in sorted(os.listdir(RECORDINGS_FOLDER))
            if not entry.startswith(".") and os.path.isdir(os.path.join(RECORDINGS_FOLDER, entry))]

# Example: "pop" -> [{"filename": "mici_0__1786747776.wav",
#                     "wav_path": "data/recordings/pop/source/mici_0__1786747776.wav",
#                     "srt_path": "data/recordings/pop/segments/mici_0__1786747776.v3.srt"}]
def get_recordings(label):
    source_dir = os.path.join(get_label_dir(label), "source")
    if not os.path.isdir(source_dir):
        return []
    srt_paths = get_srt_paths(os.path.join(get_label_dir(label), "segments"))
    return [{"filename": wav_file,
             "wav_path": os.path.join(source_dir, wav_file),
             "srt_path": get_srt_path_for_wav(srt_paths, wav_file[:-len(".wav")])}
            for wav_file in sorted(f for f in os.listdir(source_dir) if f.endswith(".wav"))]

# Detected ms across a label's srts. One that can't be parsed (hand-edited,
# cut short) counts as 0 rather than failing the whole label.
def get_detected_ms(label):
    total = 0
    for srt_path in get_srt_paths(os.path.join(get_label_dir(label), "segments")):
        try:
            total += count_label_ms_in_srt(label, srt_path, MS_PER_FRAME)
        except (OSError, ValueError, IndexError):
            pass
    return total

# Example: "mici_0__1786747776.wav" -> datetime(2026, 8, 14, 17, 49, 36), local time
def get_recorded_at(filename):
    tail = os.path.splitext(filename)[0].rsplit("__", 1)[-1]
    if not tail.isdigit():
        return None
    try:
        return datetime.fromtimestamp(int(tail))
    except (ValueError, OSError, OverflowError):
        return None

SOUND, RECORDING = "sound", "recording"

class InvalidName(Exception):
    EMPTY = "empty"
    ILLEGAL_CHARACTER = "illegal_character"
    STARTS_WITH_DOT = "starts_with_dot"
    ENDS_WITH_DOT = "ends_with_dot"
    ONLY_DIGITS = "only_digits"
    RESERVED = "reserved"
    UNWRITABLE = "unwritable"
    CONTAINS = "contains"
    PREFIX = "prefix"
    EXISTS = "exists"
    MISSING = "missing"

    def __init__(self, reason, kind, name=""):
        super().__init__(reason)
        self.reason = reason
        self.kind = kind
        self.name = name

# Path separators and what Windows forbids, so a label is one folder. "=":
# thresholds files are label_key=value lines
_ILLEGAL_NAME_CHARACTERS = re.compile(r'[<>:"/\\|?*=\x00-\x1f]')

def clean_name(name: str) -> str:
    """A sound's name, e.g. "  pop " -> "pop". No leading dot: get_labels skips
    those. No trailing one: Windows drops it, so "pop." is the folder "pop"."""
    cleaned = (name or "").strip()
    if not cleaned:
        raise InvalidName(InvalidName.EMPTY, SOUND)
    if _ILLEGAL_NAME_CHARACTERS.search(cleaned):
        raise InvalidName(InvalidName.ILLEGAL_CHARACTER, SOUND, cleaned)
    if cleaned.startswith("."):
        raise InvalidName(InvalidName.STARTS_WITH_DOT, SOUND, cleaned)
    if cleaned.endswith("."):
        raise InvalidName(InvalidName.ENDS_WITH_DOT, SOUND, cleaned)
    # The name is the event text in its srts. Parsing splits events on "---",
    # reads a number as an srt index and silence as background
    if "---" in cleaned:
        raise InvalidName(InvalidName.CONTAINS, SOUND, "---")
    if cleaned.isnumeric():
        raise InvalidName(InvalidName.ONLY_DIGITS, SOUND, cleaned)
    if cleaned.lower() == BACKGROUND_LABEL:
        raise InvalidName(InvalidName.RESERVED, SOUND, cleaned)
    try:
        cleaned.encode(locale.getpreferredencoding(False))
    except UnicodeEncodeError:
        raise InvalidName(InvalidName.UNWRITABLE, SOUND, cleaned) from None
    return cleaned

def _source_dir(label):
    return os.path.join(get_label_dir(label), "source")

def _segments_dir(label):
    return os.path.join(get_label_dir(label), "segments")

def _require_label(label):
    # One folder under recordings/: "" or ".." would reach the folders above
    if label in ("", ".", "..") or os.path.basename(label) != label or not os.path.isdir(get_label_dir(label)):
        raise InvalidName(InvalidName.MISSING, SOUND, label)

def _require_free_label(label):
    if os.path.isdir(get_label_dir(label)):
        raise InvalidName(InvalidName.EXISTS, SOUND, label)

def create_label(name: str) -> str:
    label = clean_name(name)
    _require_free_label(label)
    os.makedirs(_source_dir(label))
    os.makedirs(_segments_dir(label))
    return label

def rename_label(old: str, new: str) -> str:
    label = clean_name(new)
    _require_label(old)
    if label == old:
        return old
    # A case-only rename finds itself on Windows and macOS
    if not (os.path.isdir(get_label_dir(label))
            and os.path.samefile(get_label_dir(old), get_label_dir(label))):
        _require_free_label(label)
    os.rename(get_label_dir(old), get_label_dir(label))
    _relabel_segments_dir(label, old)
    return label

def clone_label(source: str, new: str) -> str:
    label = clean_name(new)
    _require_label(source)
    _require_free_label(label)
    shutil.copytree(get_label_dir(source), get_label_dir(label))
    _relabel_segments_dir(label, source)
    return label

def delete_label(label: str):
    _require_label(label)
    shutil.rmtree(get_label_dir(label))

def _relabel_segments_dir(label, old_label):
    segments_dir = _segments_dir(label)
    if os.path.isdir(segments_dir):
        relabel_segment_files([os.path.join(segments_dir, f) for f in os.listdir(segments_dir)],
                              old_label, label)

def _recording_name(wav_path):
    return os.path.splitext(os.path.basename(wav_path))[0]

def _require_no_prefix_clash(name, source_dir):
    """Training finds a wav's srts by startswith, so pop.wav would read pop2's"""
    if not os.path.isdir(source_dir):
        return
    for filename in os.listdir(source_dir):
        other = os.path.splitext(filename)[0]
        if (filename.endswith(".wav") and other != name
                and (other.startswith(name) or name.startswith(other))):
            raise InvalidName(InvalidName.PREFIX, RECORDING, other)

def _require_free_recording(wav_path, new_wav):
    """Any file already under the new name, a leftover srt included: it would
    pair with the moved wav, or stop the move halfway on Windows"""
    own = _wav_files(wav_path)
    for path in _wav_files(new_wav):
        if not any(os.path.samefile(path, mine) for mine in own):
            raise InvalidName(InvalidName.EXISTS, RECORDING, _recording_name(new_wav))

def _require_recording(wav_path):
    if not os.path.isfile(wav_path):
        raise InvalidName(InvalidName.MISSING, RECORDING, _recording_name(wav_path))

# What a wav's base is followed by in segments/. Exact, so pop_2's files are
# not pop's
_SEGMENT_FILE_ENDING = re.compile(r"\.v\d+\.srt|\.MANUAL\.srt|_thresholds\.txt|_comparison\.wav")

def _wav_files(wav_path: str) -> List[str]:
    """e.g. ".../pop/source/mici_1__17.wav" -> [".../pop/source/mici_1__17.wav",
                                             ".../pop/segments/mici_1__17.v3.srt",
                                             ".../pop/segments/mici_1__17_thresholds.txt"]
    """
    base = _recording_name(wav_path)
    segments_dir = os.path.join(os.path.dirname(os.path.dirname(wav_path)), "segments")
    files = [wav_path] if os.path.isfile(wav_path) else []
    if os.path.isdir(segments_dir):
        files += [os.path.join(segments_dir, filename) for filename in sorted(os.listdir(segments_dir))
                  if filename.startswith(base) and _SEGMENT_FILE_ENDING.fullmatch(filename[len(base):])]
    return files

def _mic_and_time(name):
    """Mics recording together share the time in mici_<n>__<time>. Any other
    name is a recording of its own: (None, name), which matches no time

    e.g. "mici_2__17" -> (2, "17")
    """
    mic, _, time = name.partition("__")
    if mic.startswith("mici_") and mic[len("mici_"):].isdigit() and time:
        return int(mic[len("mici_"):]), time
    return None, (name,)

def get_recording_wavs(wav_path: str) -> List[str]:
    """Every mic's wav of this recording, this one first

    e.g. ".../pop/source/mici_1__17.wav" -> [".../pop/source/mici_1__17.wav",
                                             ".../pop/source/mici_2__17.wav"]
    """
    mic, time = _mic_and_time(_recording_name(wav_path))
    source_dir = os.path.dirname(wav_path)
    if mic is None or not os.path.isdir(source_dir):
        return [wav_path]
    return [wav_path] + [os.path.join(source_dir, filename) for filename in sorted(os.listdir(source_dir))
                         if filename.endswith(".wav") and filename != os.path.basename(wav_path)
                         and _mic_and_time(filename[:-len(".wav")])[1] == time]

def one_per_recording(recordings: List[dict]) -> List[dict]:
    """get_recordings' entries, one per recording: its lowest mic's, with
    "mics" saying how many there are

    e.g. [mici_1__17, mici_2__17, mici_1__18] -> [mici_1__17 (2 mics), mici_1__18 (1 mic)]
    """
    by_time = {}
    for rec in recordings:
        by_time.setdefault(_mic_and_time(rec["filename"][:-len(".wav")])[1], []).append(rec)
    return [dict(min(mics, key=lambda rec: _mic_and_time(rec["filename"][:-len(".wav")])[0] or 0),
                 mics=len(mics))
            for mics in by_time.values()]

def get_recording_files(wav_path: str) -> List[str]:
    return [path for wav in get_recording_wavs(wav_path) for path in _wav_files(wav)]

def delete_recording(wav_path: str) -> List[str]:
    _require_recording(wav_path)
    files = get_recording_files(wav_path)
    wavs = get_recording_wavs(wav_path)
    # Wavs last: one that fails halfway leaves the recording there to retry,
    # not srts nothing in the app can reach
    for path in [f for f in files if f not in wavs] + wavs:
        os.remove(path)
    return files

def move_recording(wav_path: str, label: str) -> str:
    """Returns this wav's new path"""
    _require_label(label)
    _require_recording(wav_path)
    wavs = get_recording_wavs(wav_path)
    for wav in wavs:
        _require_free_recording(wav, os.path.join(_source_dir(label), os.path.basename(wav)))
        _require_no_prefix_clash(_recording_name(wav), _source_dir(label))
    os.makedirs(_source_dir(label), exist_ok=True)
    os.makedirs(_segments_dir(label), exist_ok=True)
    old_label = os.path.basename(os.path.dirname(os.path.dirname(wav_path)))
    moved = []
    try:
        for wav in wavs:
            for path in _wav_files(wav):
                # By folder, not extension: _comparison.wav stays in segments/
                destination = _source_dir(label) if path == wav else _segments_dir(label)
                target = os.path.join(destination, os.path.basename(path))
                shutil.move(path, target)
                moved.append((path, target))
                relabel_segment_files([target], old_label, label)
    except OSError:
        # A locked file: put back what moved, or the recording is split across
        # two sounds and refuses to move either way
        for path, target in reversed(moved):
            shutil.move(target, path)
            relabel_segment_files([path], label, old_label)
        raise
    return os.path.join(_source_dir(label), os.path.basename(wav_path))

# A sound's name is also written inside its srts (the event text) and
# thresholds files (the keys, e.g. pop_min_dbfs). Detected time, the overlay
# and threshold overrides match on it, so a renamed or moved sound rewrites them.
def relabel_segment_files(paths, old_label, new_label):
    for path in paths:
        if path.endswith(".srt"):
            _rewrite_lines(path, lambda lines: _relabel_srt(lines, old_label, new_label))
        elif path.endswith("_thresholds.txt"):
            _rewrite_lines(path, lambda lines: _relabel_thresholds(lines, old_label, new_label))

def _relabel_srt(lines, old_label, new_label):
    out = []
    for i, line in enumerate(lines):
        is_event_text = i > 0 and "-->" in lines[i - 1]
        if is_event_text and line.strip().lower() == old_label.lower():
            line = new_label + line[len(line.rstrip("\r\n")):]
        out.append(line)
    return out

def _relabel_thresholds(lines, old_label, new_label):
    prefix = old_label.lower() + "_"
    return [new_label.lower() + "_" + line[len(prefix):] if line.lower().startswith(prefix) else line
            for line in lines]

def _rewrite_lines(path, change):
    # The platform's encoding, as lib writes and reads srts and thresholds
    with open(path, "r", newline="") as f:
        lines = f.read().splitlines(keepends=True)
    changed = change(lines)
    if changed == lines:
        return
    temp = path + ".tmp"
    try:
        with open(temp, "w", newline="") as f:
            f.writelines(changed)
        # Same mtime: the CLI's migration reads a thresholds file newer than
        # its srt as a hand edit and re-segments
        stat = os.stat(path)
        os.utime(temp, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
