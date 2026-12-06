"""The Sounds tab: choosing sounds, recording them, and what detection
does with them.

Copy only. Edited here, drawn by `gui.widgets.help_dialog`.
"""
from gui.content import tab, topic, MS_PER_FRAME
from config.config import (CURRENT_DETECTION_STRATEGY,
                           THRESHOLD_DETECTION)

# Row bodies read as their own sentence, so they start capitalised. Literal
# names (sound labels, filenames) keep their own casing.
SOUNDS_ROWS = (
    ("How it works", f"The audio is cut into {MS_PER_FRAME} ms frames and "
                     f"each one is classified on its own."),
    ("Start unique", "The opening frames are the most important to keep "
                     "unique. It's ok if the tail overlaps other sounds, "
                     "because you can throttle them."),
    ("Suggestions", None),
    ("Safe with speech", "<b>pop</b>, <b>palate</b> (palatal click), "
                         "<b>cluck</b> (alveolar click), <b>tut</b> (dental "
                         "click)."),
    ("Conflicts with speech", "Vowels (<b>ah</b>, <b>oh</b>, <b>ee</b>) and "
                              "consonants (<b>mm</b>, <b>hiss</b>, "
                              "<b>shush</b>, <b>t</b>, <b>ff</b>, <b>guh</b>, "
                              "<b>er</b>, <b>eh</b>). Usable, but you give up "
                              "voice commands while they're live, and pairs "
                              "sharing an opening (<b>uh</b> vs <b>ah</b>) "
                              "misfire."),
    ("Distractors", "Record the noises you want ignored - table bumps, throat "
                    "clears, keyboard - as their own sound, and map them to "
                    "nothing."),
)

DETECTION_ROWS = (
    ("Why", f"Most of a recording is the silence between sounds. Parrot cuts "
            f"each recording into {MS_PER_FRAME} ms frames and judges each "
            f"one as sound or silence, so training sees the sound and not "
            f"the room."),
    ("Blue bands", "The detected regions drawn over a waveform. Everything "
                   "outside them is ignored when training. Re-run detection "
                   "at a different threshold, or edit the regions by hand, "
                   "from a recording's edit view."),
    ("dBFS", "Loudness, in decibels relative to full scale: 0 is the loudest "
             "possible, more negative is quieter. The threshold is a dBFS "
             "value."),
    ("How the threshold is set", None),
    ("While recording", "Parrot listens to your noise floor and calibrates as "
                        "you go. It needs roughly ten finished sounds before "
                        "it settles, so the first few in a take are judged on "
                        "a provisional number."),
    ("By hand", "A threshold you set after pausing, or in a recording's "
                "edit view, wins for that recording only."),
    ("Discrete or continuous", "Short and punchy (a click, a pop) against "
                               "sustained (a held vowel, a hiss). Parrot "
                               "estimates this per recording because it "
                               "changes how hard short detections are "
                               "rejected. Override it when editing."),
    ("Strategy", f"How onsets, rejections and gap-mending are handled while "
                 f"segmenting. New recordings use "
                 f"<code>{CURRENT_DETECTION_STRATEGY}</code> in "
                 f"<b>{THRESHOLD_DETECTION}</b> mode (Settings): <i>strict</i> "
                 f"suits rapid back-to-back sounds, <i>lenient</i> leaves more "
                 f"room to settle. Change it per recording after pausing, or in "
                 f"its edit view. Each recording keeps its own."),
)

DETECTION_SHORT = (
    "Thresholds calibrate as you record and need ~10 sounds to settle. A "
    "threshold you set beats it, for that recording only.")

TAB = tab("sounds", "Sounds",
          "Recording the sounds a model learns.", (
    topic("sounds", "Choosing sounds", rows=SOUNDS_ROWS, diagram="frames",
          short="Which noises work as triggers, and which fight with speech.",
          shown_on="New sound dialog"),
    topic("detection", "Detection: what counts as sound", rows=DETECTION_ROWS,
          short=DETECTION_SHORT, shown_on="Edit recording"),
))
