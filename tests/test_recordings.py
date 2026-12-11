import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from lib import recordings
from lib.srt import current_v_ending, manual_ending


class RecordingsFolder(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        patch = mock.patch.object(recordings, "RECORDINGS_FOLDER", self.dir)
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def touch(self, *parts):
        path = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
        return path


class TestRecordings(RecordingsFolder):

    def test_labels_are_folders_in_order(self):
        self.touch("pop", "source", "a.wav")
        os.makedirs(os.path.join(self.dir, "click"))
        os.makedirs(os.path.join(self.dir, ".hidden"))
        self.touch("notes.txt")
        self.assertEqual(recordings.get_labels(), ["click", "pop"])

    def test_no_recordings_folder(self):
        with mock.patch.object(recordings, "RECORDINGS_FOLDER", os.path.join(self.dir, "gone")):
            self.assertEqual(recordings.get_labels(), [])

    def test_each_wav_with_its_srt(self):
        wav = self.touch("pop", "source", "mici_1__100.wav")
        unsegmented = self.touch("pop", "source", "mici_1__200.wav")
        self.touch("pop", "source", "notes.txt")
        srt = self.touch("pop", "segments", "mici_1__100" + current_v_ending)
        self.assertEqual(recordings.get_recordings("pop"), [
            {"filename": "mici_1__100.wav", "wav_path": wav, "srt_path": srt},
            {"filename": "mici_1__200.wav", "wav_path": unsegmented, "srt_path": None},
        ])

    def test_manual_srt_wins(self):
        self.touch("pop", "source", "a.wav")
        self.touch("pop", "segments", "a" + current_v_ending)
        manual = self.touch("pop", "segments", "a" + manual_ending)
        self.assertEqual(recordings.get_recordings("pop")[0]["srt_path"], manual)

    def test_no_source_folder(self):
        os.makedirs(os.path.join(self.dir, "pop"))
        self.assertEqual(recordings.get_recordings("pop"), [])

    def test_detected_ms_skips_an_srt_it_cant_parse(self):
        good = self.touch("pop", "segments", "a" + current_v_ending)
        with open(good, "w") as f:
            f.write("1\n00:00:01,000 --> 00:00:01,600\npop\n\n")
        bad = self.touch("pop", "segments", "b" + current_v_ending)
        with open(bad, "w") as f:
            f.write("1\nnot a time --> also not\npop\n\n")
        self.assertEqual(recordings.get_detected_ms("pop"), 600)

    def test_detected_ms_without_segments(self):
        os.makedirs(os.path.join(self.dir, "pop"))
        self.assertEqual(recordings.get_detected_ms("pop"), 0)


class TestRecordedAt(unittest.TestCase):

    def test_from_the_name(self):
        self.assertEqual(recordings.get_recorded_at("mici_1__1693668038.wav"),
                         datetime.fromtimestamp(1693668038))

    def test_without_extension(self):
        self.assertEqual(recordings.get_recorded_at("mici_1__1693668038"),
                         datetime.fromtimestamp(1693668038))

    def test_no_time_in_the_name(self):
        for name in ("pop.wav", "mici_1__take2.wav", "mici_1__99999999999999999999.wav"):
            with self.subTest(name=name):
                self.assertIsNone(recordings.get_recorded_at(name))


class TestCleanName(unittest.TestCase):

    def test_trimmed(self):
        self.assertEqual(recordings.clean_name("  pop "), "pop")

    def test_rejected(self):
        InvalidName = recordings.InvalidName
        cases = [(None, InvalidName.EMPTY), ("  ", InvalidName.EMPTY),
                 ("a/b", InvalidName.ILLEGAL_CHARACTER), ("a\\b", InvalidName.ILLEGAL_CHARACTER),
                 ("a:b", InvalidName.ILLEGAL_CHARACTER), ("a=b", InvalidName.ILLEGAL_CHARACTER),
                 ("..", InvalidName.STARTS_WITH_DOT), (".pop", InvalidName.STARTS_WITH_DOT),
                 ("pop.", InvalidName.ENDS_WITH_DOT), ("42", InvalidName.ONLY_DIGITS),
                 ("silence", InvalidName.RESERVED), ("Silence", InvalidName.RESERVED),
                 ("pop---x", InvalidName.CONTAINS)]
        for name, reason in cases:
            with self.subTest(name=name):
                with self.assertRaises(InvalidName) as raised:
                    recordings.clean_name(name)
                self.assertEqual(raised.exception.reason, reason)


    def test_sound_name_the_srt_encoding_cant_write(self):
        with mock.patch.object(recordings.locale, "getpreferredencoding", return_value="cp1252"):
            with self.assertRaises(recordings.InvalidName) as raised:
                recordings.clean_name("ポップ")
        self.assertEqual(raised.exception.reason, recordings.InvalidName.UNWRITABLE)


class LabelsFolder(RecordingsFolder):

    def assertRefused(self, reason, kind, name, op, *args):
        with self.assertRaises(recordings.InvalidName) as raised:
            op(*args)
        self.assertEqual((raised.exception.reason, raised.exception.kind, raised.exception.name),
                         (reason, kind, name))

    def write(self, *parts, text):
        path = self.touch(*parts)
        with open(path, "w", newline="") as f:
            f.write(text)
        return path

    def read(self, *parts):
        with open(os.path.join(self.dir, *parts), newline="") as f:
            return f.read()

    def pop_take(self, name="mici_1__17", label="pop"):
        wav = self.touch(label, "source", name + ".wav")
        self.write(label, "segments", name + current_v_ending,
                   text="1\n00:00:00,250 --> 00:00:00,500\npop\n\n")
        self.write(label, "segments", name + "_thresholds.txt", text="pop_min_dbfs=-40\n")
        return wav


class TestCreateLabel(LabelsFolder):

    def test_source_and_segments(self):
        self.assertEqual(recordings.create_label(" pop "), "pop")
        self.assertTrue(os.path.isdir(os.path.join(self.dir, "pop", "source")))
        self.assertTrue(os.path.isdir(os.path.join(self.dir, "pop", "segments")))
        self.assertEqual(recordings.get_labels(), ["pop"])

    def test_exists(self):
        os.makedirs(os.path.join(self.dir, "pop"))
        self.assertRefused(recordings.InvalidName.EXISTS, recordings.SOUND, "pop",
                           recordings.create_label, "pop")


class TestRenameLabel(LabelsFolder):

    def test_folder_and_the_name_inside_its_files(self):
        self.pop_take()
        self.assertEqual(recordings.rename_label("pop", "tut"), "tut")
        self.assertEqual(recordings.get_labels(), ["tut"])
        self.assertIn("\ntut\n", self.read("tut", "segments", "mici_1__17" + current_v_ending))
        self.assertEqual(self.read("tut", "segments", "mici_1__17_thresholds.txt"), "tut_min_dbfs=-40\n")

    def test_relabel_keeps_mtimes(self):
        self.pop_take()
        srt = os.path.join(self.dir, "pop", "segments", "mici_1__17" + current_v_ending)
        thresholds = os.path.join(self.dir, "pop", "segments", "mici_1__17_thresholds.txt")
        os.utime(srt, ns=(1000_123456789, 1000_123456789))
        os.utime(thresholds, ns=(900_987654321, 900_987654321))
        before = [os.stat(srt).st_mtime_ns, os.stat(thresholds).st_mtime_ns]
        recordings.rename_label("pop", "tut")
        segments = os.path.join(self.dir, "tut", "segments")
        self.assertEqual([os.stat(os.path.join(segments, "mici_1__17" + current_v_ending)).st_mtime_ns,
                          os.stat(os.path.join(segments, "mici_1__17_thresholds.txt")).st_mtime_ns], before)
        self.assertEqual(sorted(os.listdir(os.path.join(self.dir, "tut", "segments"))),
                         ["mici_1__17" + current_v_ending, "mici_1__17_thresholds.txt"])

    def test_case_only(self):
        self.pop_take()
        self.assertEqual(recordings.rename_label("pop", "Pop"), "Pop")
        self.assertEqual(recordings.get_labels(), ["Pop"])

    def test_refused(self):
        InvalidName = recordings.InvalidName
        os.makedirs(os.path.join(self.dir, "pop"))
        os.makedirs(os.path.join(self.dir, "click"))
        self.assertRefused(InvalidName.EXISTS, recordings.SOUND, "click", recordings.rename_label, "pop", "click")
        self.assertRefused(InvalidName.MISSING, recordings.SOUND, "gone", recordings.rename_label, "gone", "new")
        self.assertRefused(InvalidName.EMPTY, recordings.SOUND, "", recordings.rename_label, "pop", " ")


class TestCloneLabel(LabelsFolder):

    def test_copy_relabelled_original_kept(self):
        self.pop_take()
        self.assertEqual(recordings.clone_label("pop", "tut"), "tut")
        self.assertEqual(recordings.get_labels(), ["pop", "tut"])
        self.assertEqual(self.read("tut", "segments", "mici_1__17_thresholds.txt"), "tut_min_dbfs=-40\n")
        self.assertEqual(self.read("pop", "segments", "mici_1__17_thresholds.txt"), "pop_min_dbfs=-40\n")

    def test_exists(self):
        os.makedirs(os.path.join(self.dir, "pop"))
        os.makedirs(os.path.join(self.dir, "click"))
        self.assertRefused(recordings.InvalidName.EXISTS, recordings.SOUND, "click",
                           recordings.clone_label, "pop", "click")


class TestDeleteLabel(LabelsFolder):

    def test_everything_under_it(self):
        self.pop_take()
        recordings.delete_label("pop")
        self.assertEqual(recordings.get_labels(), [])

    def test_missing(self):
        self.assertRefused(recordings.InvalidName.MISSING, recordings.SOUND, "pop",
                           recordings.delete_label, "pop")

    def test_never_above_one_sound(self):
        self.pop_take()
        for label in ("", ".", "..", os.path.join("pop", "source")):
            with self.subTest(label=label):
                with self.assertRaises(recordings.InvalidName):
                    recordings.delete_label(label)
        self.assertEqual(recordings.get_labels(), ["pop"])


class TestGetRecordingFiles(RecordingsFolder):

    def test_wav_then_segment_files(self):
        wav = self.touch("pop", "source", "mici_1__17.wav")
        srt = self.touch("pop", "segments", "mici_1__17" + current_v_ending)
        manual = self.touch("pop", "segments", "mici_1__17" + manual_ending)
        thresholds = self.touch("pop", "segments", "mici_1__17_thresholds.txt")
        self.touch("pop", "source", "mici_1__170.wav")
        self.touch("pop", "segments", "mici_1__170" + current_v_ending)
        self.touch("pop", "segments", "mici_1__17_2" + current_v_ending)
        self.touch("pop", "segments", "mici_1__17.old" + current_v_ending)
        self.assertEqual(recordings.get_recording_files(wav),
                         [wav, manual, srt, thresholds])

    def test_wav_gone(self):
        srt = self.touch("pop", "segments", "mici_1__17" + current_v_ending)
        wav = os.path.join(self.dir, "pop", "source", "mici_1__17.wav")
        self.assertEqual(recordings.get_recording_files(wav), [srt])


class TestGetRecordingWavs(RecordingsFolder):

    def test_mics_recorded_together(self):
        one = self.touch("pop", "source", "mici_1__17.wav")
        two = self.touch("pop", "source", "mici_2__17.wav")
        self.touch("pop", "source", "mici_1__170.wav")
        self.assertEqual(recordings.get_recording_wavs(two), [two, one])

    def test_a_name_without_a_time_is_one_wav(self):
        wav = self.touch("pop", "source", "pop.wav")
        self.touch("pop", "source", "pop__2.wav")
        self.touch("pop", "source", "mici_1__pop.wav")
        self.assertEqual(recordings.get_recording_wavs(wav), [wav])


class TestOnePerRecording(unittest.TestCase):

    def entry(self, name):
        return {"filename": name + ".wav", "wav_path": name + ".wav", "srt_path": None}

    def test_lowest_mic_with_a_count(self):
        recs = [self.entry(n) for n in ("17", "mici_12__17", "mici_1__18", "mici_2__17", "pop")]
        self.assertEqual([(r["filename"], r["mics"]) for r in recordings.one_per_recording(recs)],
                         [("17.wav", 1), ("mici_2__17.wav", 2), ("mici_1__18.wav", 1), ("pop.wav", 1)])


class TestDeleteRecording(LabelsFolder):

    def test_only_its_files(self):
        wav = self.touch("pop", "source", "mici_1__17.wav")
        srt = self.touch("pop", "segments", "mici_1__17" + current_v_ending)
        other = self.touch("pop", "segments", "mici_1__170" + current_v_ending)
        self.assertEqual(recordings.delete_recording(wav), [wav, srt])
        self.assertFalse(os.path.exists(wav) or os.path.exists(srt))
        self.assertTrue(os.path.exists(other))

    def test_every_mic(self):
        wav = self.pop_take()
        self.pop_take("mici_2__17")
        kept = self.pop_take("mici_1__18")
        recordings.delete_recording(wav)
        self.assertEqual(os.listdir(os.path.join(self.dir, "pop", "source")), [os.path.basename(kept)])

    def test_wav_last(self):
        wav = self.pop_take()
        removed = []
        real_remove = os.remove
        with mock.patch.object(recordings.os, "remove", side_effect=lambda p: (removed.append(p), real_remove(p))):
            recordings.delete_recording(wav)
        self.assertEqual(removed[-1], wav)

    def test_already_gone(self):
        wav = os.path.join(self.dir, "pop", "source", "mici_1__17.wav")
        self.assertRefused(recordings.InvalidName.MISSING, recordings.RECORDING, "mici_1__17",
                           recordings.delete_recording, wav)


class TestMoveRecording(LabelsFolder):

    def test_files_follow_and_are_relabelled(self):
        wav = self.pop_take()
        comparison = self.touch("pop", "segments", "mici_1__17_comparison.wav")
        os.makedirs(os.path.join(self.dir, "tut"))
        new_wav = recordings.move_recording(wav, "tut")
        self.assertEqual(new_wav, os.path.join(self.dir, "tut", "source", "mici_1__17.wav"))
        self.assertEqual(os.listdir(os.path.join(self.dir, "tut", "source")), ["mici_1__17.wav"])
        self.assertIn("mici_1__17_comparison.wav", os.listdir(os.path.join(self.dir, "tut", "segments")))
        self.assertFalse(os.path.exists(comparison))
        self.assertEqual(self.read("tut", "segments", "mici_1__17_thresholds.txt"), "tut_min_dbfs=-40\n")

    def test_every_mic(self):
        wav = self.pop_take("mici_2__17")
        self.pop_take()
        os.makedirs(os.path.join(self.dir, "tut"))
        self.assertEqual(recordings.move_recording(wav, "tut"), os.path.join(self.dir, "tut", "source", "mici_2__17.wav"))
        self.assertEqual(sorted(os.listdir(os.path.join(self.dir, "tut", "source"))), ["mici_1__17.wav", "mici_2__17.wav"])
        self.assertEqual(os.listdir(os.path.join(self.dir, "pop", "source")), [])
        self.assertEqual(self.read("tut", "segments", "mici_1__17_thresholds.txt"), "tut_min_dbfs=-40\n")

    def test_a_locked_file_puts_back_what_moved(self):
        wav = self.pop_take()
        self.pop_take("mici_2__17")
        os.makedirs(os.path.join(self.dir, "tut"))
        real_move = recordings.shutil.move
        def move(src, dst):
            if src.endswith("mici_2__17_thresholds.txt"):
                raise PermissionError(13, "locked", src)
            return real_move(src, dst)
        with mock.patch.object(recordings.shutil, "move", side_effect=move):
            with self.assertRaises(PermissionError):
                recordings.move_recording(wav, "tut")
        self.assertEqual(len(os.listdir(os.path.join(self.dir, "pop", "source"))), 2)
        self.assertEqual(len(os.listdir(os.path.join(self.dir, "pop", "segments"))), 4)
        self.assertEqual(os.listdir(os.path.join(self.dir, "tut", "source")), [])
        self.assertEqual(self.read("pop", "segments", "mici_1__17_thresholds.txt"), "pop_min_dbfs=-40\n")
        self.assertIn("\npop\n", self.read("pop", "segments", "mici_1__17" + current_v_ending))

    def test_refused_before_any_mic_moves(self):
        InvalidName = recordings.InvalidName
        wav = self.pop_take()
        self.pop_take("mici_2__17")
        self.pop_take("mici_2__17", label="tut")
        self.assertRefused(InvalidName.EXISTS, recordings.RECORDING, "mici_2__17", recordings.move_recording, wav, "tut")
        self.assertEqual(len(os.listdir(os.path.join(self.dir, "pop", "source"))), 2)
        self.assertRefused(InvalidName.MISSING, recordings.SOUND, "gone", recordings.move_recording, wav, "gone")
        os.makedirs(os.path.join(self.dir, "click"))
        self.pop_take("mici_1__1", label="click")
        self.assertRefused(InvalidName.PREFIX, recordings.RECORDING, "mici_1__1", recordings.move_recording, wav, "click")
        os.makedirs(os.path.join(self.dir, "hiss"))
        self.touch("hiss", "segments", "mici_1__17" + manual_ending)
        self.assertRefused(InvalidName.EXISTS, recordings.RECORDING, "mici_1__17", recordings.move_recording, wav, "hiss")


class TestRelabelSegmentFiles(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w", newline="") as f:
            f.write(text)
        return path

    def read(self, path):
        with open(path, newline="") as f:
            return f.read()

    def test_srt(self):
        path = self.write("a.v3.srt", "1\r\n00:00:00,250 --> 00:00:00,500\r\nPop\r\n\r\n"
                                      "2\r\n00:00:01,000 --> 00:00:01,250\r\npop\r\n\r\n")
        recordings.relabel_segment_files([path], "pop", "click")
        self.assertEqual(self.read(path), "1\r\n00:00:00,250 --> 00:00:00,500\r\nclick\r\n\r\n"
                                          "2\r\n00:00:01,000 --> 00:00:01,250\r\nclick\r\n\r\n")

    def test_srt_other_text_kept(self):
        text = "1\n00:00:00,250 --> 00:00:00,500\npopping\n\npop\n"
        path = self.write("a.MANUAL.srt", text)
        recordings.relabel_segment_files([path], "pop", "click")
        self.assertEqual(self.read(path), text)

    def test_thresholds(self):
        path = self.write("a_thresholds.txt", "pop_duration_type=discrete\npop_min_dbfs=-30.5\n")
        recordings.relabel_segment_files([path], "Pop", "Click")
        self.assertEqual(self.read(path), "click_duration_type=discrete\nclick_min_dbfs=-30.5\n")

    def test_other_files_untouched(self):
        wav = self.write("a.wav", "pop")
        comparison = self.write("a_comparison.wav", "pop")
        recordings.relabel_segment_files([wav, comparison], "pop", "click")
        self.assertEqual(self.read(wav), "pop")
        self.assertEqual(self.read(comparison), "pop")


if __name__ == "__main__":
    unittest.main()
