import os
from PyQt6.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QLabel, QTreeWidget, QTreeWidgetItem,
    QHeaderView, QSplitter, QScrollArea, QFrame, QPushButton,
    QMenu, QInputDialog, QMessageBox
)
from PyQt6.QtCore import Qt, QEvent
from PyQt6.QtGui import QColor
from gui.widgets.recording_card import RecordingCard
from gui.widgets.view_options import ViewOptions
from gui.widgets.audio_graph import GRAPH_DISPLAY_WAVEFORM, GRAPH_DISPLAY_SPECTROGRAM
from gui.widgets.confirm_dialog import confirm_destructive
from gui.widgets.new_sound_dialog import prompt_new_sound_name
from gui.services import library_ops
from gui import components, keys, theme
from gui.formatters import duration_text, spoken_duration
from gui.timing import debounced, staggered, next_tick
from lib.recordings import get_label_dir, get_recording_files, get_recording_wavs
from lib.print_status import get_quantity_rating, QUANTITIES
from lib.wav import wav_duration

SOUND_COLUMN, DATA_COLUMN, DETECTED_COLUMN = 0, 1, 2

CARD_KEYS = (
    (keys.unmodified(Qt.Key.Key_Space),   RecordingCard.toggle_play),
    (keys.is_go_to_start,                 RecordingCard.go_to_start),
    (keys.unmodified(Qt.Key.Key_Left),    RecordingCard.seek_back),
    (keys.unmodified(Qt.Key.Key_Right),   RecordingCard.seek_forward),
    (keys.unmodified(Qt.Key.Key_Z),       RecordingCard.toggle_zoom),
    (keys.unmodified(Qt.Key.Key_Escape),  RecordingCard.deselect_or_go_to_start),
)
CARD_ACTIONS_THAT_REPEAT = (RecordingCard.seek_back, RecordingCard.seek_forward)

KEYBINDING_HINT = (f"Space play  ·  ←→ seek  ·  {keys.go_to_start_key_name()} start  ·  "
                   "Z zoom  ·  Esc deselect/start  ·  N normalize  ·  S spectrogram  ·  "
                   "D detection  ·  E expand  ·  ↑↓ select")


def _card_action(event):
    for matches, action in CARD_KEYS:
        if matches(event):
            return action
    return None


# Decision - hotkeys take priority over type-to-search since we're not dealing
# with a very big set and user can use arrows
PAGE_LETTERS = (Qt.Key.Key_N, Qt.Key.Key_S, Qt.Key.Key_D, Qt.Key.Key_E, Qt.Key.Key_Z)


def _sound_list_keeps(event):
    """Home for its first sound, and letters so typing a name finds it."""
    return event.key() == Qt.Key.Key_Home or (
        event.text().isalnum() and event.key() not in PAGE_LETTERS)


class SoundsPage(QWidget):
    """
    ┌ sound_list ─────────┐┌ sound_header ────────────────────────────────────────────┐
    │ Sound  Data  Detect.││ sound_title                                     menu_btn │
    │ pop    Good  1m 04s ││ sound_stats                                              │
    │ ss     Good   51.0s ││ sound_quantity                                           │
    │                     ││                                             view_options │
    │                     │├ cards_scroll ────────────────────────────────────────────┤
    │                     ││ ┌ cards_container ─────────────────────────────────────┐ │
    │                     ││ │ ┌ RecordingCard ───────────────────────────────────┐ │ │
    │                     ││ │ │ header                                           │ │ │
    │                     ││ │ │ .:|:..:||:..:|:.. audio_graph ..:|:..:||:..:|:.. │ │ │
    │                     ││ │ └──────────────────────────────────────────────────┘ │ │
    │                     ││ │ ┌ RecordingCard ───────────────────────────────────┐ │ │
    │                     ││ │ │ header                                           │ │ │
    │                     ││ │ │ .:|:..:||:..:|:.. audio_graph ..:|:..:||:..:|:.. │ │ │
    │                     ││ │ └──────────────────────────────────────────────────┘ │ │
    │ new_sound_btn       ││ └──────────────────────────────────────────────────────┘ │
    └─────────────────────┘└──────────────────────────────────────────────────────────┘
    """

    def __init__(self, app_state, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self._cards = []
        self._active_card = None     # last started
        self._selected_card = None   # keyboard target
        self._graph_display = GRAPH_DISPLAY_WAVEFORM
        self._normalized = True
        self._regions_visible = True
        self._scroll_and_card_to_restore = None

        # Stagger audio graph builds to not stall the main thread (50-220 ms each)
        self._audio_graphs_build = staggered(RecordingCard.build_audio_graph, owner=self)
        # Same for switching display: a long take's spectrogram is ~60 ms
        self._graph_displays_set = staggered(
            lambda card: card.set_graph_display(self._graph_display), owner=self)

        self._setup_ui()
        self._sound_list_populate()
        self.app_state.recordings_changed.connect(self._sound_list_populate)

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(12, 12, 8, 12)
        self.left_title = QLabel("Sounds")
        left_layout.addWidget(self.left_title)
        self.sound_list = QTreeWidget()
        self.sound_list.setAccessibleName("Sounds")
        self.sound_list.setAccessibleDescription("Space plays or pauses a recording")
        self.sound_list.setHeaderLabels(["Sound", "Data", "Detected"])
        self.sound_list.setRootIsDecorated(False)
        self.sound_list.setUniformRowHeights(True)
        header = self.sound_list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(SOUND_COLUMN, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(DATA_COLUMN, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(DETECTED_COLUMN, QHeaderView.ResizeMode.ResizeToContents)
        # Debounce sound change in case arrow key is held
        self.sound_list.currentItemChanged.connect(
            debounced(self._cards_show_selected, wait_ms=15, owner=self))
        self.sound_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.sound_list.customContextMenuRequested.connect(self._on_list_context_menu)
        self.sound_list.installEventFilter(self)
        left_layout.addWidget(self.sound_list)
        # Where keyboard navigation to this page lands
        self.setFocusProxy(self.sound_list)

        new_sound_btn = QPushButton("+ New sound")
        new_sound_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        new_sound_btn.setToolTip("Create a new (empty) sound")
        new_sound_btn.clicked.connect(self._on_new_sound)
        left_layout.addWidget(new_sound_btn)

        left.setMinimumWidth(280)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self._sound_header_build())

        self.cards_scroll = QScrollArea()
        self.cards_scroll.setWidgetResizable(True)
        self.cards_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.cards_scroll.setObjectName("cardsScroll")
        self.cards_scroll.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.cards_scroll.setAccessibleName("Recordings")
        self.cards_scroll.installEventFilter(self)
        # Always on: wheel scroll over a graph zooms it instead of scrolling the page
        self.cards_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.cards_scroll.setWidget(self._cards_container_new()[0])
        right_layout.addWidget(self.cards_scroll)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 900])

        t = theme.colors()
        self.left_title.setStyleSheet(components.heading_style("card"))
        self.sound_title.setStyleSheet(components.heading_style("title"))
        self.sound_stats.setStyleSheet(f"color: {t['text_dim']};")
        self.sound_quantity.setStyleSheet(f"color: {t['text_dim']}; margin-top: 2px;")
        self.sound_header.setStyleSheet(
            f"QFrame#soundHeader {{ background-color: {t['toolbar']}; "
            f"border-bottom: 1px solid {t['border']}; }}")
        self.cards_scroll.setStyleSheet(
            f"QScrollBar:vertical {{ width: 16px; background: {t['base']}; }} "
            # Transparent until focused, so the ring doesn't shift the cards
            f"QScrollArea#cardsScroll {{ border: 2px solid transparent; }} "
            f"QScrollArea#cardsScroll:focus {{ border: 2px solid {t['focus']}; }}")

    def _sound_header_build(self):
        header = QFrame()
        header.setObjectName("soundHeader")
        self.sound_header = header
        v = QVBoxLayout(header)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(2)

        title_row = QHBoxLayout()
        self.sound_title = QLabel("")
        title_row.addWidget(self.sound_title)
        title_row.addStretch()
        self.menu_btn = components.more_button(
            "Rename, clone, open folder, or delete this sound", "Sound actions",
            self._fill_sound_menu)
        title_row.addWidget(self.menu_btn)
        v.addLayout(title_row)
        self.sound_stats = QLabel("")
        v.addWidget(self.sound_stats)
        self.sound_quantity = QLabel("")
        v.addWidget(self.sound_quantity)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 10, 0, 0)
        actions.addStretch()
        self.view_options = ViewOptions()
        self.view_options.setAccessibleName("View options")
        self._add_view_options()
        actions.addWidget(self.view_options)
        v.addLayout(actions)
        return header

    def _add_view_options(self):
        self.view_options.add_choice(
            [("Waveform", "S", GRAPH_DISPLAY_WAVEFORM),
             ("Spectrogram", "S", GRAPH_DISPLAY_SPECTROGRAM)],
            lambda: self._graph_display, self._cards_set_graph_display)
        self.view_options.add_toggle(
            "Normalize", "N", lambda: self._normalized, self._toggle_normalized,
            enabled=lambda: self._graph_display == GRAPH_DISPLAY_WAVEFORM)
        self.view_options.add_toggle(
            "Detection", "D", lambda: self._regions_visible, self._toggle_regions_visible)

    # ---- data ----------------------------------------------------------

    def _sound_list_populate(self):
        prev_label = self._current_label()
        prev_row = max(self.sound_list.currentIndex().row(), 0)
        self.sound_list.blockSignals(True)
        self.sound_list.clear()
        for label in self.app_state.get_sound_labels():
            duration_ms = self.app_state.get_label_duration_ms(label)
            duration = duration_text(duration_ms / 1000.0)
            quantity, _pct = get_quantity_rating(duration_ms)
            item = QTreeWidgetItem([label, quantity, duration])
            item.setData(SOUND_COLUMN, Qt.ItemDataRole.UserRole, label)
            # A screen reader reads only the first column otherwise
            item.setData(SOUND_COLUMN, Qt.ItemDataRole.AccessibleTextRole,
                         f"{label}, {quantity} data, {spoken_duration(duration_ms / 1000.0)} detected")
            color = theme.QUANTITY_COLORS.get(quantity)
            if color:
                item.setForeground(DATA_COLUMN, QColor(color))
            item.setTextAlignment(DETECTED_COLUMN, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.sound_list.addTopLevelItem(item)
        self.sound_list.blockSignals(False)

        count = self.sound_list.topLevelItemCount()
        if count == 0:
            self._cards_populate(None)
            return
        target = next((self.sound_list.topLevelItem(i) for i in range(count)
                       if self.sound_list.topLevelItem(i).data(
                           SOUND_COLUMN, Qt.ItemDataRole.UserRole) == prev_label),
                      # Gone: the sound now in its row
                      self.sound_list.topLevelItem(min(prev_row, count - 1)))
        self.sound_list.setCurrentItem(target)

    # ---- cards: one per recording of the selected sound -----------------

    def _cards_show_selected(self):
        self._cards_populate(self.sound_list.currentItem())

    def _cards_populate(self, item):
        """Builds a new container of placeholder cards off-screen and swaps it
        in, so the sound shows in one repaint. Audio graphs fill in after, and
        the old container is freed once the new one is on screen.

        sound_list change (debounced) -> _cards_show_selected -> here
            _sound_header_update
            _cards_build
                _cards_container_new
                _card_new, per recording
            _cards_swap_in
            _mark_selected, the first card
            _cards_set_tab_order
            _audio_graphs_build (staggered)
            _cards_destroy_later -> _cards_destroy
        """
        self._audio_graphs_build.cancel()
        self._graph_displays_set.cancel()
        label = item.data(SOUND_COLUMN, Qt.ItemDataRole.UserRole) if item else None
        recordings = self.app_state.get_recordings_for_label(label) if label else []
        self._sound_header_update(label, recordings)
        for card in self._cards:
            card.stop()
        self._active_card = None
        self._selected_card = None
        old_cards = self._cards
        cards_container, self._cards = self._cards_build(label, recordings)
        old_cards_container = self._cards_swap_in(cards_container)
        if self._cards:
            self._mark_selected(self._cards[0])
        self._cards_set_tab_order()
        self._audio_graphs_build(self._cards)
        self._cards_destroy_later(old_cards, old_cards_container)
        if self._scroll_and_card_to_restore is not None:
            scroll_and_card, self._scroll_and_card_to_restore = self._scroll_and_card_to_restore, None
            next_tick(lambda: self._focus_where_card_was(*scroll_and_card))

    def _focus_where_card_was(self, scroll, index):
        """The card now in its place, or the list once none are left. Keeps
        the scroll instead of jumping to the top."""
        self.cards_scroll.verticalScrollBar().setValue(scroll)
        if self._cards:
            card = self._cards[min(index, len(self._cards) - 1)]
            card.play_btn.setFocus(Qt.FocusReason.OtherFocusReason)
            self.cards_scroll.ensureWidgetVisible(card)
        else:
            self.sound_list.setFocus(Qt.FocusReason.OtherFocusReason)

    def _cards_build(self, label, recordings):
        """A placeholder card per recording, no audio graphs. Or the empty state."""
        cards_container, layout = self._cards_container_new()
        if label is None:
            components.center_in(layout, components.EmptyState("No sounds yet"))
        elif not recordings:
            components.center_in(layout, components.EmptyState(
                f"“{label}” has no recordings yet"))

        cards = [self._card_new(label, rec) for rec in recordings]
        for card in cards:
            layout.insertWidget(layout.count() - 1, card)
        return cards_container, cards

    def _card_new(self, label, rec):
        """One recording's card, in the current view options."""
        base = os.path.splitext(rec["filename"])[0]
        card = RecordingCard(base, label, rec["wav_path"], rec["srt_path"], rec["mics"])
        card.set_graph_display(self._graph_display)
        card.set_normalized(self._normalized)
        card.set_regions_visible(self._regions_visible)
        card.playback_started.connect(self._on_card_playback_started)
        card.picked.connect(self._select_card)
        card.range_selected.connect(self._on_card_range_selected)
        card.playback_failed.connect(self._on_card_playback_failed)
        card.action.connect(self._on_card_action)
        card.play_btn.installEventFilter(self)
        card.menu_btn.installEventFilter(self)
        return card

    def _cards_container_new(self):
        """The empty container the cards stack in, top-aligned. Goes in cards_scroll."""
        cards_container = QWidget()
        layout = QVBoxLayout(cards_container)
        layout.setContentsMargins(20, 12, 24, 12)
        layout.setSpacing(10)
        layout.addStretch()
        return cards_container, layout

    def _cards_swap_in(self, cards_container):
        """Returns the container it replaced."""
        old = self.cards_scroll.takeWidget()
        self.cards_scroll.setWidget(cards_container)
        return old

    def _cards_set_tab_order(self):
        """Order: cards_scroll, Play 1, ⋯ 1, Play 2 ..."""
        previous = self.cards_scroll
        for card in self._cards:
            QWidget.setTabOrder(previous, card.play_btn)
            QWidget.setTabOrder(card.play_btn, card.menu_btn)
            previous = card.menu_btn

    def _cards_destroy_later(self, cards, cards_container):
        """Once the new cards have painted: a built audio graph takes ~10 ms to free,
        and switching sounds shouldn't wait on the last one's cleanup."""
        next_tick(lambda: self._cards_destroy(cards, cards_container))

    def _cards_destroy(self, cards, cards_container):
        for card in cards:
            card.cleanup()
        cards_container.setParent(None)
        cards_container.deleteLater()

    # ---- header --------------------------------------------------------

    def _sound_header_update(self, label, recordings):
        self.sound_header.setVisible(label is not None)
        if label is None:
            self.cards_scroll.setAccessibleName("Recordings")
            return
        self.sound_title.setText(label)
        self.menu_btn.setAccessibleName(f"Actions for {label}")
        count = len(recordings)
        recorded_s = sum(wav_duration(r["wav_path"]) for r in recordings)
        detected_ms = self.app_state.get_label_duration_ms(label)
        noun = "recording" if count == 1 else "recordings"
        self.cards_scroll.setAccessibleName(f"{count} {noun} of {label}")
        self.sound_stats.setText(f"{count} {noun}   ·   {duration_text(recorded_s)} recorded")
        self.sound_quantity.setVisible(count > 0)
        if count:
            self._sound_quantity_update(detected_ms)

    def _sound_quantity_update(self, detected_ms):
        quantity, percent_to_next = get_quantity_rating(detected_ms)
        color = theme.QUANTITY_COLORS.get(quantity, theme.colors()["text"])
        tail = ""
        if quantity != QUANTITIES["excellent"]:
            names = list(QUANTITIES.values())
            next_quantity = names[names.index(quantity) + 1]
            tail = f"   ·   {int(percent_to_next)}% toward “{next_quantity}”"
        self.sound_quantity.setText(
            f"Data quantity:  <b style='color:{color};'>{quantity}</b>"
            f"   ({duration_text(detected_ms / 1000.0)} of detected sound){tail}"
        )

    def _cards_set_graph_display(self, graph_display):
        self._graph_display = graph_display
        self._graph_displays_set(self._cards)

    def _toggle_graph_display(self):
        self._cards_set_graph_display(
            GRAPH_DISPLAY_SPECTROGRAM if self._graph_display == GRAPH_DISPLAY_WAVEFORM
            else GRAPH_DISPLAY_WAVEFORM)

    def _toggle_normalized(self):
        # Normalize scales the waveform's height. Spectrograms are always scaled
        # to each take's loudest bin
        if self._graph_display != GRAPH_DISPLAY_WAVEFORM:
            return
        self._normalized = not self._normalized
        for card in self._cards:
            card.set_normalized(self._normalized)

    def _toggle_regions_visible(self):
        self._regions_visible = not self._regions_visible
        for card in self._cards:
            card.set_regions_visible(self._regions_visible)

    def _on_card_playback_started(self, card):
        for other in self._cards:
            if other is not card:
                other.stop()
        self._active_card = card

    def _on_card_range_selected(self, card):
        for other in self._cards:
            if other is not card:
                other.deselect()
        # deselect() restarts a playing card, which selects it
        self._select_card(card)

    def _select_card(self, card):
        """Builds its audio graph ahead of the staggered queue: it's about to be used."""
        card.build_audio_graph()
        if card is not self._selected_card:
            self._mark_selected(card)

    def _mark_selected(self, card):
        if self._selected_card is not None:
            self._selected_card.set_selected(False)
        self._selected_card = card
        card.set_selected(True)

    def _step_selection(self, step):
        index = self._cards.index(self._selected_card) if self._selected_card in self._cards else 0
        card = self._cards[max(0, min(len(self._cards) - 1, index + step))]
        self._select_card(card)
        self.cards_scroll.ensureWidgetVisible(card)

    def _on_card_playback_failed(self, message):
        QMessageBox.warning(self, "Playback", message)

    def eventFilter(self, obj, event):
        if (event.type() == QEvent.Type.KeyPress and obj is self.sound_list
                and keys.has_no_modifiers(event) and event.key() in PAGE_LETTERS):
            self.keyPressEvent(event)
            return True   # never type-to-find, even on a sound with nothing to act on
        # A focused button would move focus on the arrows instead
        if (event.type() == QEvent.Type.KeyPress and keys.has_no_modifiers(event)
                and event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down)
                and any(obj in (c.play_btn, c.menu_btn) for c in self._cards)):
            self._step_selection(-1 if event.key() == Qt.Key.Key_Up else 1)
            card = self._selected_card
            # An unreadable card's Play is disabled and can't take focus
            (card.play_btn if card.play_btn.isEnabled() else card.menu_btn).setFocus(
                Qt.FocusReason.OtherFocusReason)
            return True
        # The card area would scroll on the arrows; the page's keys win
        if event.type() == QEvent.Type.KeyPress and (
                (obj is self.cards_scroll
                 and event.key() not in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab))
                or (_card_action(event) and self._card_for_keys() is not None
                    and not (obj is self.sound_list and _sound_list_keeps(event)))):
            event.accept()
            self.keyPressEvent(event)
            return event.isAccepted()
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        action = _card_action(event)
        # The list passes up its own keys it has no use for, like Home on the first sound
        if action is not None and not (self.sound_list.hasFocus() and _sound_list_keeps(event)):
            card = self._card_for_keys()
            if card is not None and not (event.isAutoRepeat()
                                         and action not in CARD_ACTIONS_THAT_REPEAT):
                action(card)
            return
        if not self._cards or not keys.has_no_modifiers(event):
            super().keyPressEvent(event)
            return
        key = event.key()
        toggle = self._toggle_for_key(key)
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self._step_selection(1 if key == Qt.Key.Key_Down else -1)
        elif toggle is None:
            super().keyPressEvent(event)
        elif not event.isAutoRepeat():
            toggle()
            self.view_options.sync()

    def _toggle_selected_expanded(self):
        card = self._selected_card
        card.toggle_expanded()
        # Lay out the new height first, or the scroll range is still the old one
        card.layout().activate()
        self.cards_scroll.widget().layout().activate()
        QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        self.cards_scroll.ensureWidgetVisible(card)

    def _toggle_for_key(self, key):
        return {
            Qt.Key.Key_E: self._toggle_selected_expanded,
            Qt.Key.Key_N: self._toggle_normalized,
            Qt.Key.Key_S: self._toggle_graph_display,
            Qt.Key.Key_D: self._toggle_regions_visible,
        }.get(key)

    def keybinding_hint(self):
        return KEYBINDING_HINT

    def _card_for_keys(self):
        """The selected card. If it's unreadable, the one playing, else the
        first that can play."""
        card = self._selected_card
        if card is not None and card.playable():
            return card
        if self._active_card is not None and self._active_card._playing:
            return self._active_card
        return next((c for c in self._cards if c.playable()), None)

    def _current_label(self):
        item = self.sound_list.currentItem()
        return item.data(SOUND_COLUMN, Qt.ItemDataRole.UserRole) if item else None

    def _select_label_by_name(self, name):
        for i in range(self.sound_list.topLevelItemCount()):
            item = self.sound_list.topLevelItem(i)
            if item.data(SOUND_COLUMN, Qt.ItemDataRole.UserRole) == name:
                self.sound_list.setCurrentItem(item)
                return

    def _on_list_context_menu(self, pos):
        item = self.sound_list.itemAt(pos)
        if item is None:
            return
        self.sound_list.setCurrentItem(item)
        menu = QMenu(self)
        self._fill_sound_menu(menu)
        menu.exec(self.sound_list.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def _fill_sound_menu(self, menu):
        menu.addAction("Rename…", self._on_rename_sound)
        menu.addAction("Clone…", self._on_clone_sound)
        menu.addAction("Open folder", self._on_open_sound_folder)
        menu.addSeparator()
        menu.addAction("Delete sound", self._on_delete_sound)

    def _on_new_sound(self):
        name = prompt_new_sound_name(self)
        if name is None:
            return
        try:
            label = self.app_state.create_sound(name)
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Couldn't create sound", str(exc))
            return
        self._select_label_by_name(label)

    def _on_rename_sound(self):
        label = self._current_label()
        if not label:
            return
        new, ok = QInputDialog.getText(self, "Rename sound", "New name:", text=label)
        if not ok:
            return
        try:
            new_label = self.app_state.rename_sound(label, new)
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Rename failed", str(exc))
            return
        self._select_label_by_name(new_label)

    def _on_clone_sound(self):
        label = self._current_label()
        if not label:
            return
        new, ok = QInputDialog.getText(self, "Clone sound",
                                       "Name for the copy:", text=f"{label}_copy")
        if not ok:
            return
        try:
            new_label = self.app_state.clone_sound(label, new)
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Clone failed", str(exc))
            return
        self._select_label_by_name(new_label)

    def _on_open_sound_folder(self):
        label = self._current_label()
        if not label:
            return
        try:
            library_ops.open_in_file_manager(get_label_dir(label))
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Couldn't open folder", str(exc))

    def _on_delete_sound(self):
        label = self._current_label()
        if not label:
            return
        count = len(self.app_state.get_recordings_for_label(label))
        body = (f"This permanently deletes the sound “{label}”"
                + ("." if not count else
                   " and its recording." if count == 1 else f" and its {count} recordings."))
        if confirm_destructive(self, title=f"Delete sound “{label}”?", body=body,
                               confirm_text=label, confirm_label="Delete sound"):
            try:
                self.app_state.delete_sound(label)
            except library_ops.LibraryOpError as exc:
                QMessageBox.warning(self, "Delete failed", str(exc))

    def _on_card_action(self, card, action):
        if action == "delete":
            self._delete_recording(card)
        elif action == "move":
            self._move_recording(card)
        elif action == "open":
            self._open_recording_folder(card)

    def _remember_scroll_and_card(self, card):
        # Its first card: every mic's card of the recording goes
        wavs = get_recording_wavs(card.wav_path)
        index = next((i for i, c in enumerate(self._cards) if c.wav_path in wavs), None)
        if index is not None:
            self._scroll_and_card_to_restore = (self.cards_scroll.verticalScrollBar().value(), index)

    def _delete_recording(self, card):
        detail = "\n".join(os.path.basename(f) for f in get_recording_files(card.wav_path))
        body = (f"This permanently deletes this recording from the sound “{card.label}”, "
                f"along with its detection data.")
        if confirm_destructive(self, title=f"Delete this recording from “{card.label}”?",
                               body=body, detail=detail, confirm_label="Delete recording"):
            self._remember_scroll_and_card(card)
            try:
                card.stop()
                self.app_state.delete_recording(card.wav_path)
            except library_ops.LibraryOpError as exc:
                if exc.refused:
                    self._scroll_and_card_to_restore = None
                QMessageBox.warning(self, "Delete failed", str(exc))

    def _move_recording(self, card):
        others = [l for l in self.app_state.get_sound_labels() if l != card.label]
        if not others:
            QMessageBox.information(self, "Move recording",
                                    "There's no other sound to move it to.")
            return
        dest, ok = QInputDialog.getItem(self, "Move recording", "Move to sound:", others, 0, False)
        if not ok or not dest:
            return
        self._remember_scroll_and_card(card)
        try:
            self.app_state.move_recording(card.wav_path, dest)
        except library_ops.LibraryOpError as exc:
            if exc.refused:
                self._scroll_and_card_to_restore = None
            QMessageBox.warning(self, "Move failed", str(exc))

    def _open_recording_folder(self, card):
        try:
            library_ops.open_in_file_manager(card.wav_path)
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Couldn't open folder", str(exc))
