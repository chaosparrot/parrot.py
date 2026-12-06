"""Settings about the screen, not about the sounds: how a pane was sized.

Kept apart from `data/code/config.py`, which is parrot's own configuration and
read by the CLI too. Nothing here changes what parrot records or detects.
"""
import json
import os

from lib.default_config import DATA_DIR


def path():
    return os.path.join(DATA_DIR, "ui.json")


def read():
    try:
        with open(path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def get(key, default=None):
    value = read().get(key)
    return default if value is None else value


def set_value(key, value):
    data = read()
    data[key] = value
    target = path()
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    tmp = target + ".incoming"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, target)
