"""The playback device, picked in the toolbar's Audio menu.

System default until a pick, which lasts until close. PortAudio reads the
default at init, so an OS change shows after a Rescan. Not saved: indices shift
with hardware.
"""
import sounddevice as sd
from gui.services import playback


def _is_output(device):
    return device.get("max_output_channels", 0) > 0


def _output_device(index):
    """The device at `index`, or None if there isn't one or it can't play."""
    if index is None:
        return None
    try:
        device = sd.query_devices(index)
        return device if _is_output(device) else None
    except Exception:
        return None


output_index = None
# None while following the system default. Not an index: those shift on a
# rescan.
_picked_name_and_api = None


def _pin_output(index):
    """Playback opens on ``sd.default``. None unpins, back to the OS default."""
    sd.default.device[1] = index


def system_default_index():
    """The OS default output, whatever is pinned. None if there's none."""
    try:
        index = sd.query_hostapis(sd.default.hostapi)["default_output_device"]
    except Exception:
        return None
    return index if index >= 0 else None


def follow_system_default():
    global output_index, _picked_name_and_api
    _pin_output(None)
    _picked_name_and_api = None
    output_index = system_default_index()


def set_output(index):
    global output_index, _picked_name_and_api
    device = _output_device(index)
    if not device:
        return
    _pin_output(index)
    output_index = index
    _picked_name_and_api = (device["name"], device.get("hostapi"))


def following_system_default():
    return _picked_name_and_api is None


follow_system_default()


# MME cuts every name to 31 characters ("Voicemeeter Out B3 (VB-Audio Vo").
# The other Windows host APIs list the same device whole.
_MME_NAME_LIMIT = 31


def _full_name(name, all_devices):
    """Display only. Shortest wins (WDM-KS adds " Wave")."""
    if len(name) != _MME_NAME_LIMIT:
        return name
    longer = [d["name"] for d in all_devices
              if _is_output(d) and len(d["name"]) > len(name)
              and d["name"].startswith(name)]
    return min(longer, key=len) if longer else name


def output_devices():
    """[(index, full name)] on the default host API (the others are
    duplicates)."""
    try:
        api = sd.default.hostapi
        all_devices = list(sd.query_devices())
    except Exception:
        return []
    return [(i, _full_name(d["name"], all_devices))
            for i, d in enumerate(all_devices)
            if d.get("hostapi") == api and _is_output(d)]


def output_name():
    return device_name(output_index)


def device_name(index):
    """Full name of the output at `index`, None if there's no such device."""
    device = _output_device(index)
    if not device:
        return None
    try:
        return _full_name(device["name"], list(sd.query_devices()))
    except Exception:
        return device["name"]


def _find_output(name, api, all_devices):
    for i, d in enumerate(all_devices):
        if d["name"] == name and d.get("hostapi") == api and _is_output(d):
            return i
    return None


def _portaudio_reinitialize():
    """False if it stayed down."""
    try:
        sd._terminate()
    except Exception:
        pass              # already down, from a failed rescan: just bring it up
    try:
        sd._initialize()
    except Exception:
        return False
    return True


def rescan():
    """Relist hardware. PortAudio lists devices once, at init, so only a
    terminate/initialize cycle sees one plugged in since: ~340 ms on Windows,
    hence a button. Undefined with a stream open, so playback stops first.
    """
    global output_index
    playback.shutdown()
    if not _portaudio_reinitialize():
        return
    picked_index = None
    if _picked_name_and_api:
        try:
            picked_index = _find_output(*_picked_name_and_api,
                                        list(sd.query_devices()))
        except Exception:
            pass
    if picked_index is None:
        follow_system_default()
    else:
        _pin_output(picked_index)
        output_index = picked_index
