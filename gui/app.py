from PyQt6.QtWidgets import QApplication
from gui import theme, indicator_style


def create_app(argv):
    app = QApplication(argv)
    app.setApplicationName("Parrot.py")
    indicator_style.install(app)
    theme.apply(app)

    # Imported after QApplication: the window pulls in config, which imports
    # pyautogui, and that claims Windows DPI awareness if it gets there first.
    from gui.main_window import MainWindow

    from gui.services import playback
    app.aboutToQuit.connect(playback.shutdown)

    window = MainWindow()
    window.show()
    # Strong reference: `window` is only a local, and once create_app() returns
    # GC would delete the C++ widget (and every child) under the event loop.
    app._main_window = window

    return app
