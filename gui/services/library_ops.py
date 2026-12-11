"""Words lib's refusals and file errors for the GUI, and opens folders."""
import contextlib
import os
import sys
import shutil
import subprocess

from lib.recordings import InvalidName


class LibraryOpError(Exception):
    """A user-facing problem performing a library operation. refused: lib said
    no before touching any file."""

    def __init__(self, message, refused=False):
        super().__init__(message)
        self.refused = refused


_INVALID_NAME_TEXT = {
    InvalidName.EMPTY: "Please enter a {kind} name.",
    InvalidName.ILLEGAL_CHARACTER: "A {kind} name can't contain any of: < > : \" / \\ | ? * =",
    InvalidName.STARTS_WITH_DOT: "A {kind} name can't start with a dot.",
    InvalidName.ENDS_WITH_DOT: "A {kind} name can't end with a dot.",
    InvalidName.ONLY_DIGITS: "A {kind} name can't be only digits.",
    InvalidName.RESERVED: "'{name}' is reserved for the gaps between sounds.",
    InvalidName.UNWRITABLE: "'{name}' has characters this computer can't write into srt files.",
    InvalidName.CONTAINS: "A {kind} name can't contain “{name}”.",
    InvalidName.PREFIX: "That sound has a recording named '{name}', too close for training to tell their detection files apart.",
    InvalidName.EXISTS: "A {kind} called '{name}' already exists.",
    InvalidName.MISSING: "{Kind} '{name}' no longer exists.",
}


@contextlib.contextmanager
def user_facing_errors():
    """Raises lib's refusals and OSError as LibraryOpError, e.g. a file Windows
    has locked. Callers catch only LibraryOpError, and an exception escaping a
    Qt slot kills the app."""
    try:
        yield
    except InvalidName as exc:
        raise LibraryOpError(_INVALID_NAME_TEXT[exc.reason].format(
            kind=exc.kind, Kind=exc.kind.capitalize(), name=exc.name),
            # Gone from disk: the list is what's out of date
            refused=exc.reason != InvalidName.MISSING) from None
    except OSError as exc:
        raise LibraryOpError(f"{exc.strerror or exc}: {exc.filename or ''}".rstrip(": ")) from exc
    except UnicodeError as exc:   # a name the platform's encoding can't write
        raise LibraryOpError(f"Couldn't write that name: {exc.reason}") from exc


def open_in_file_manager(path):
    """Open ``path`` (a directory, or the folder containing a file) in the
    platform's file manager. Best-effort; raises on a hard failure."""
    if not os.path.exists(path):
        raise LibraryOpError("That location no longer exists.")
    target = path if os.path.isdir(path) else os.path.dirname(path)
    abs_target = os.path.abspath(target)
    try:
        if sys.platform == "win32":
            os.startfile(abs_target)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", abs_target])
        else:
            # Linux/WSL: try wslview (opens Windows Explorer from WSL) first,
            # then fall back to xdg-open.
            for opener in ("wslview", "xdg-open"):
                if shutil.which(opener):
                    subprocess.Popen([opener, abs_target])
                    break
            else:
                raise LibraryOpError("No file manager found to open the folder.")
    except LibraryOpError:
        raise
    except Exception as exc:
        raise LibraryOpError(f"Couldn't open the folder: {exc}")
