"""Read/write user-overridable settings.

``config/config.py`` ends with ``from data.code.config import *``, so anything
assigned in ``data/code/config.py`` overrides ``lib/default_config.py``. This
module sets ``KEY = <repr>`` lines in that file so the Settings page can
persist choices. Values that the app reads only at import
time take effect on the next launch - the Settings page says so.
"""
import os
import ast

from config.config import DATA_DIR

USER_CONFIG_PATH = os.path.join(DATA_DIR, "code", "config.py")


def read_user_config():
    """Parse ``data/code/config.py`` into a dict of {key: python value}.
    Only simple literal assignments are understood; anything else is ignored
    for reading but preserved on write."""
    values = {}
    if not os.path.isfile(USER_CONFIG_PATH):
        return values
    try:
        with open(USER_CONFIG_PATH, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError):
        return values
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
    return values


def write_user_config(updates):
    """Set ``updates`` (key -> value) in the user config file as ``KEY = repr``
    lines. Everything else stays as written, comments included: it is the CLI's
    config too. Refuses a file that doesn't parse rather than guess at it."""
    os.makedirs(os.path.dirname(USER_CONFIG_PATH), exist_ok=True)
    lines = []
    if os.path.isfile(USER_CONFIG_PATH):
        with open(USER_CONFIG_PATH, "r", encoding="utf-8") as f:
            text = f.read()
        tree = ast.parse(text)
        # Whole statements, so a value spread over lines goes with its key
        replaced = set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id in updates for t in node.targets):
                replaced.update(range(node.lineno - 1, node.end_lineno))
        lines = [line for i, line in enumerate(text.splitlines()) if i not in replaced]
    lines += [f"{key} = {value!r}" for key, value in updates.items()]
    with open(USER_CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
