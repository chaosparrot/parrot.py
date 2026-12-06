from PyQt6.QtWidgets import (QMainWindow, QToolBar, QStackedWidget, QApplication,
                             QStatusBar, QWidget, QSizePolicy, QMessageBox,
                             QScrollArea)
from PyQt6.QtGui import QAction, QActionGroup
from PyQt6.QtCore import Qt
from gui import theme
from gui.state import AppState
from gui.pages.home import HomePage
from gui.pages.sounds import SoundsPage
from gui.pages.models import ModelsPage
from gui.pages.settings import SettingsPage
from gui.widgets.audio_menu import AudioMenu
from gui.widgets.elided_label import ElidedLabel


class MainWindow(QMainWindow):
    """
    ┌ toolbar ─────────────────────────────────────────────────┐
    │ [ Home ] [ Sounds ] ...    nav_actions       [ Audio ▾ ] │
    ├ page_stack ──────────────────────────────────────────────┤
    │ individual page shown by _show_page(), or a sub-view:    │
    │ recording_view / edit_view, opened from Sounds           │
    │                                                          │
    │                                                          │
    ├ status_bar ──────────────────────────────────────────────┤
    │ keyboard shortcuts if applicable                         │
    └──────────────────────────────────────────────────────────┘
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Parrot.py")
        self.resize(1200, 800)
        self.setMinimumSize(900, 600)

        self.app_state = AppState(self)

        self.page_stack = QStackedWidget()
        self.setCentralWidget(self.page_stack)

        self.home_page = HomePage(self.app_state, self)
        self.home_page.navigate.connect(self._go_to_page)
        self.sounds_page = SoundsPage(self.app_state, self)
        self.sounds_page.record_requested.connect(self._open_recording)
        self.sounds_page.edit_requested.connect(self._open_edit)
        self.pages = {
            "Home": self.home_page,
            "Sounds": self.sounds_page,
            "Models": ModelsPage(self.app_state, self),
            "Settings": SettingsPage(self.app_state, self),
        }
        for page in self.pages.values():
            self.page_stack.addWidget(page)
        # Sub-views, built on first use: the record screen opens a mic.
        self.recording_view = None
        self.edit_view = None
        # A tab clicked from a sub-view, shown once it has left
        self._pending_nav = None
        self.page_stack.currentChanged.connect(self._on_stack_changed)

        toolbar = self.toolbar = QToolBar("Navigation")
        toolbar.setMovable(False)
        # Without this, right-clicking the toolbar opens a Qt menu with a
        # "Navigation" checkbox. Unticking it hides the tabs, with no way to
        # get them back short of restarting.
        toolbar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        group = QActionGroup(self)
        group.setExclusive(True)

        self.nav_actions = {}
        for name in self.pages:
            action = QAction(name, self)
            action.setCheckable(True)
            group.addAction(action)
            toolbar.addAction(action)
            # Qt default is NoFocus. TabFocus so a click doesn't leave a ring
            toolbar.widgetForAction(action).setFocusPolicy(Qt.FocusPolicy.TabFocus)
            action.triggered.connect(lambda _checked, n=name: self._on_nav(n))
            self.nav_actions[name] = action
        self.nav_actions["Home"].setChecked(True)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        # The one place mics and playback are picked.
        self.audio_menu = AudioMenu(self.app_state)
        toolbar.addWidget(self.audio_menu)

        # Permanent widgets only: showMessage() would hide them
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.keys_label = ElidedLabel("")
        self.keys_label.setStyleSheet(f"color: {theme.colors()['text_dim']}; padding-right: 8px;")
        self.status_bar.addPermanentWidget(self.keys_label, 1)
        self._wire_keybindings(self.sounds_page)
        self._refresh_keys_label()
        # Otherwise Qt focuses the first Tab stop on launch, and the Home tab
        # keeps a ring no click clears
        self.home_page.setFocus()

    # ---- tab order ----------------------------------------------------

    def focusNextPrevChild(self, forward):
        """Tab walks toolbar, current page, status bar.

        Qt's own order is build order. Sub-views and Sounds' cards are built
        after the toolbar, so Tab would jump from the toolbar into the middle
        of a page."""
        page = self.page_stack.currentWidget()
        order = [w for region in (self.toolbar, page, self.status_bar)
                 for w in self._focus_chain(region)]
        # a focus proxy (a spin box's line edit, a plot's viewport) hands
        # focus to its owner, which is in the list on its own
        stops = [w for w in order if w.focusPolicy() & Qt.FocusPolicy.TabFocus
                 and w.focusProxy() is None and w.isVisible() and w.isEnabled()]
        if not stops:
            return super().focusNextPrevChild(forward)
        focused = QApplication.focusWidget()
        # a page can step forward from somewhere else, e.g. Sounds from its
        # selected card
        if forward and hasattr(page, "tab_anchor"):
            focused = page.tab_anchor(focused)
        if focused in order:
            i = order.index(focused)
            ahead = (order[i + 1:] + order[:i] if forward
                     else order[:i][::-1] + order[i + 1:][::-1])
            target = next((w for w in ahead if w in stops), stops[0])
        else:
            target = stops[0] if forward else stops[-1]
        reason = Qt.FocusReason.TabFocusReason if forward else Qt.FocusReason.BacktabFocusReason
        target.setFocus(reason)
        scroll = target.parentWidget()
        while scroll is not None and not isinstance(scroll, QScrollArea):
            scroll = scroll.parentWidget()
        if scroll is not None:
            scroll.ensureWidgetVisible(target)
        return True

    def _focus_chain(self, region):
        """region and its descendants, in Qt's focus chain order."""
        found, w = [region], region.nextInFocusChain()
        while w is not region:
            if region.isAncestorOf(w):
                found.append(w)
            w = w.nextInFocusChain()
        return found

    # ---- pages ----------------------------------------------------------

    def _go_to_page(self, name):
        """Navigation from page buttons: keeps the toolbar checked state in sync."""
        if name in self.nav_actions:
            self.nav_actions[name].setChecked(True)
            self._show_page(name)

    def _show_page(self, name):
        self.page_stack.setCurrentWidget(self.pages[name])

    def _on_nav(self, name):
        """A tab is another way out of a sub-view, so it asks what Back asks."""
        view = self.page_stack.currentWidget()
        if view is None or view not in (self.recording_view, self.edit_view):
            self._show_page(name)
            return
        # Sounds stays the checked tab until the view has actually left.
        self.nav_actions["Sounds"].setChecked(True)
        self._pending_nav = name
        if not view.request_leave():
            self._pending_nav = None   # cancelled, or busy

    # ---- sub-views -----------------------------------------------------

    def _get_recording_view(self):
        if self.recording_view is None:
            from gui.pages.recording_view import RecordingView
            self.recording_view = RecordingView(self.app_state, self)
            self.recording_view.done.connect(self._return_to_sounds)
            self.recording_view.detection.finished.connect(self._on_leave_pass)
            self._wire_keybindings(self.recording_view)
            self.page_stack.addWidget(self.recording_view)
        return self.recording_view

    def _get_edit_view(self):
        if self.edit_view is None:
            from gui.pages.edit_view import EditRecordingView
            self.edit_view = EditRecordingView(self.app_state, self)
            self.edit_view.done.connect(self._return_to_sounds)
            self.edit_view.detection.finished.connect(self._on_leave_pass)
            self._wire_keybindings(self.edit_view)
            self.page_stack.addWidget(self.edit_view)
        return self.edit_view

    def _open_recording(self, label):
        view = self._get_recording_view()
        if label:
            view.start_for(label)
        else:
            view.start_new()
        self.page_stack.setCurrentWidget(view)

    def _open_edit(self, wav_path):
        view = self._get_edit_view()
        view.start_for(wav_path)
        self.page_stack.setCurrentWidget(view)

    def _on_leave_pass(self, ok):
        """The pass a tab was waiting on failed, so the view stays."""
        if not ok:
            self._pending_nav = None

    def _return_to_sounds(self, label):
        self.page_stack.setCurrentWidget(self.sounds_page)
        self.nav_actions["Sounds"].setChecked(True)
        if label:
            self.sounds_page._select_label_by_name(label)
        name, self._pending_nav = self._pending_nav, None
        if name:
            self._go_to_page(name)

    def _on_stack_changed(self, _index):
        current = self.page_stack.currentWidget()
        if self.recording_view is not None and current is not self.recording_view:
            self.recording_view.stop_worker()
            self.recording_view.editor.stop_playback()
            self.recording_view.release_mics()
        if self.edit_view is not None and current is not self.edit_view:
            self.edit_view.stop_playback()
        # Focus moves with the page, so a ring from the last page doesn't
        # linger. A page draws none, and Tab starts from it
        current.setFocus()
        self._refresh_keys_label()

    # ---- quitting -------------------------------------------------------

    def at_risk(self):
        """Everything quitting would throw away, in words."""
        losses = []
        if self.recording_view is not None and self.recording_view.worker:
            losses.append("the rest of a recording in progress (what's recorded is kept)")
        if self.edit_view is not None and self.edit_view.history.is_dirty():
            losses.append(f"unsaved edits to “{self.edit_view.label}”")
        for view in (self.edit_view, self.recording_view):
            if view is not None and view.detection.has_pending():
                losses.append(f"an unapplied threshold "
                              f"({view.detection.pending_summary()})")
        return losses

    def _clear_histories(self):
        """Undo snapshots are wav copies in the temp folder."""
        for view in (self.recording_view, self.edit_view):
            if view is not None:
                view.history.clear()

    def closeEvent(self, event):
        # A worker rewriting a wav can't be stopped part way, and deleting its
        # running thread aborts the process.
        writing = [v for v in (self.recording_view, self.edit_view)
                   if v is not None and v._busy()]
        if writing:
            QMessageBox.information(self, "Still writing",
                                    "A take is still being written. Quit once it's done.")
            event.ignore()
            return
        losses = self.at_risk()
        if not losses:
            self._clear_histories()
            if self.recording_view is not None:
                self.recording_view.shutdown()   # mics and retiring threads
            event.accept()
            return
        box = QMessageBox(self)
        box.setWindowTitle("Quit?")
        box.setText("This closes Parrot.py.\n\nYou would lose:\n\n"
                    + "\n".join(f"  ·  {item}" for item in losses))
        go = box.addButton("Quit", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() is go:
            # Edits are on disk from the moment they're made; Save only keeps them.
            if self.edit_view is not None and self.edit_view.history.is_dirty():
                self.edit_view.history.revert_to_baseline()
            self._clear_histories()
            if self.recording_view is not None:
                self.recording_view.shutdown()
            event.accept()
        else:
            event.ignore()

    # ---- keybinding status bar -----------------------------------------

    def _wire_keybindings(self, page):
        """Let a page push live keybinding updates (e.g. when its mode changes)
        into the status bar, but only while it's the visible page."""
        sig = getattr(page, "keybindings_changed", None)
        if sig is not None:
            sig.connect(lambda p=page: self._refresh_keys_label()
                        if self.page_stack.currentWidget() is p else None)

    def _refresh_keys_label(self):
        """The shown page's keys, from its keybinding_hint(), if it has one."""
        hint = getattr(self.page_stack.currentWidget(), "keybinding_hint", None)
        self.keys_label.setText(hint() if callable(hint) else "")
