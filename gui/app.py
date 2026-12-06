from PyQt6.QtWidgets import QApplication
import pyqtgraph as pg
from gui import theme, indicator_style
from gui.widgets import space_guard, wheel_guard


def create_app(argv):
    app = QApplication(argv)
    app.setApplicationName("Parrot.py")
    # Fusion, with checkbox and radio indicators that read on a dark theme.
    indicator_style.install(app)
    pg.setConfigOptions(antialias=True)
    theme.apply(app, theme.current_name())
    # A scroll over a combo scrolls the page; Space presses a focused button.
    wheel_guard.install(app)
    space_guard.install(app)

    # Imported after QApplication: the window pulls in config, which imports
    # pyautogui, and that claims Windows DPI awareness if it gets there first.
    from gui.main_window import MainWindow

    # Playback writes to PortAudio on a background thread. Quitting without
    # waiting for it tears the interpreter down mid-write, which segfaults.
    from gui.services import playback
    app.aboutToQuit.connect(playback.shutdown)

    window = MainWindow()
    window.show()
    # Strong reference: `window` is only a local, and once create_app() returns
    # GC would delete the C++ widget (and every child) under the event loop.
    app._main_window = window

    return app
