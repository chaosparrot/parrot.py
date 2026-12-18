import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gui.services import audio_devices
from gui.services.audio_devices import _find_output, _full_name


def _out(name, api=0):
    return {"name": name, "hostapi": api, "max_output_channels": 2}


def _mic(name, api=0):
    return {"name": name, "hostapi": api, "max_output_channels": 0}


class FakeSounddevice:
    """Enough of sounddevice for rescan: each init lists the next hardware."""

    def __init__(self, *lists):
        self._lists, self.devices = list(lists[1:]), lists[0]
        self.default = mock.Mock(hostapi=0, device=[None, None])
        self.os_default = 0

    def query_devices(self, index=None):
        return self.devices if index is None else self.devices[index]

    def query_hostapis(self, _api):
        return {"default_output_device": self.os_default}

    def _terminate(self):
        pass

    def _initialize(self):
        self.devices = self._lists.pop(0)


class TestRescan(unittest.TestCase):
    def rescan(self, before, after, pick=None, os_default_after=0):
        sd = FakeSounddevice(before, after)
        with mock.patch.object(audio_devices, "sd", sd):
            audio_devices.follow_system_default()
            if pick is not None:
                audio_devices.set_output(pick)
            sd.os_default = os_default_after
            audio_devices.rescan()
        return sd

    def test_pick_found_at_its_new_index(self):
        sd = self.rescan([_out("Speakers"), _out("Headset")],
                         [_out("Speakers"), _out("Webcam"), _out("Headset")],
                         pick=1)
        self.assertEqual(audio_devices.output_index, 2)
        self.assertEqual(sd.default.device[1], 2)
        self.assertFalse(audio_devices.following_system_default())

    def test_gone_pick_follows_default(self):
        sd = self.rescan([_out("Speakers"), _out("Headset")],
                         [_out("Speakers"), _out("Webcam")], pick=1)
        self.assertEqual(audio_devices.output_index, 0)
        self.assertIsNone(sd.default.device[1])
        self.assertTrue(audio_devices.following_system_default())

    def test_failed_rescan_keeps_the_pick(self):
        sd = FakeSounddevice([_out("Speakers"), _out("Headset")],
                    [_out("Speakers"), _out("Webcam"), _out("Headset")])
        with mock.patch.object(audio_devices, "sd", sd):
            audio_devices.follow_system_default()
            audio_devices.set_output(1)
            with mock.patch.object(sd, "_initialize", side_effect=OSError):
                audio_devices.rescan()
            audio_devices.rescan()
        self.assertEqual(audio_devices.output_index, 2)

    def test_no_pick_takes_the_new_default(self):
        sd = self.rescan([_out("Speakers")],
                         [_out("Speakers"), _out("Headset")], os_default_after=1)
        self.assertEqual(audio_devices.output_index, 1)
        self.assertIsNone(sd.default.device[1])


class TestFindOutput(unittest.TestCase):
    def test_same_name_on_another_api_is_skipped(self):
        devices = [_out("Headphones", 1), _out("Headphones", 0)]
        self.assertEqual(_find_output("Headphones", 0, devices), 1)

    def test_gone(self):
        self.assertIsNone(_find_output("Headphones", 0, [_out("Speakers")]))

    def test_inputs_never_match(self):
        self.assertIsNone(_find_output("Headset", 0, [_mic("Headset")]))


class TestFullName(unittest.TestCase):
    MME_CUT = "Voicemeeter Out B3 (VB-Audio Vo"

    def test_mme_cut_completed_by_shortest(self):
        devices = [_out(self.MME_CUT, 0),
                   _out("Voicemeeter Out B3 (VB-Audio Voicemeeter VAIO)", 1),
                   _out("Voicemeeter Out B3 (VB-Audio Voicemeeter VAIO) Wave", 2)]
        self.assertEqual(_full_name(self.MME_CUT, devices),
                         "Voicemeeter Out B3 (VB-Audio Voicemeeter VAIO)")

    def test_cut_kept_without_a_longer_one(self):
        self.assertEqual(_full_name(self.MME_CUT, [_out(self.MME_CUT)]),
                         self.MME_CUT)

    def test_other_lengths_untouched(self):
        self.assertEqual(_full_name("Speakers", [_out("Speakers (Realtek)", 1)]),
                         "Speakers")


if __name__ == "__main__":
    unittest.main()
