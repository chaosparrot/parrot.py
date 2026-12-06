import os
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QTreeWidget, QTreeWidgetItem,
    QHeaderView, QSplitter, QScrollArea, QFrame, QPushButton,
    QMenu, QInputDialog, QMessageBox, QDialog, QLineEdit, QDialogButtonBox
)
from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6 import sip
from gui.widgets.recording_card import RecordingCard
from gui.widgets.view_bar import ViewBar
from gui.widgets.audio_graph import GRAPH_DISPLAY_WAVEFORM, GRAPH_DISPLAY_SPECTROGRAM
from gui.timing import debounced, staggered, next_tick
from gui.widgets.confirm_dialog import confirm_destructive
from gui.services import library_ops
from gui.widgets import help_dialog
from gui import components, keys, theme
from gui.formatters import duration_text, spoken_duration
from lib.recordings import get_label_dir, get_recorded_at
from lib.print_status import get_quantity_rating, QUANTITIES
from lib.wav import wav_duration
from gui import content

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
                   "D detection  ·  E expand  ·  R add recording  ·  ↑↓ select")


def _card_action(event):
    for matches, action in CARD_KEYS:
        if matches(event):
            return action
    return None


def _sound_list_keeps(event):
    """Home for its first sound, and letters so typing a name finds it."""
    return event.key() == Qt.Key.Key_Home or event.text().isalnum()


def _newest_first(recordings):
    """By when each take was recorded, the time in its name. The files sort by
    mic first (mici_12 before mici_19 before mici_1), which scatters a sound
    recorded on more than one mic. A name without one goes by file date."""
    def recorded(rec):
        stamp = get_recorded_at(rec["filename"])
        if stamp is not None:
            return stamp.timestamp()
        try:
            return os.path.getmtime(rec["wav_path"])
        except OSError:
            return 0.0
    # A take's mics share a time; filename keeps them in a steady order
    by_name = sorted(recordings, key=lambda rec: rec["filename"])
    return sorted(by_name, key=recorded, reverse=True)


class SoundsPage(QWidget):
    """
    ┌ sound_list ─────────┐┌ sound_header ────────────────────────────────────────────┐
    │ Sound  Data  Detect.││ sound_title                                     menu_btn │
    │ pop    Good  1m 04s ││ sound_stats                                              │
    │ ss     Good   51.0s ││ sound_quantity                                           │
    │                     ││ add_recording_btn                               view_bar │
    │                     │├ cards_scroll ────────────────────────────────────────────┤
    │                     ││ ┌ cards_container ─────────────────────────────────────┐ │
    │                     ││ │ ┌ RecordingCard ───────────────────────────────────┐ │ │
    │                     ││ │ │ header                                           │ │ │
    │                     ││ │ │ .:|:..:||:..:|:.. audio_graph ..:|:..:||:..:|:.. │ │ │
    │                     ││ │ └──────────────────────────────────────────────────┘ │ │
    │                     ││ └──────────────────────────────────────────────────────┘ │
    └─────────────────────┘└──────────────────────────────────────────────────────────┘
    """

    # Requests for the full-screen sub-views, handled by MainWindow.
    record_requested = pyqtSignal(str)   # "" = new sound, else add to this label
    edit_requested = pyqtSignal(str)     # wav_path of the recording to edit

    def __init__(self, app_state, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self._cards = []
        self._active_card = None     # last started
        self._selected_card = None   # keyboard target
        self._graph_display = GRAPH_DISPLAY_WAVEFORM
        self._normalized = True
        self._regions_visible = True

        # Stagger audio graph builds to not stall the main thread (50-220 ms each)
        self._audio_graphs_build = staggered(RecordingCard.build_audio_graph, owner=self)
        # Same for switching display: a long take's spectrogram is ~60 ms
        self._graph_displays_set = staggered(
            lambda card: card.set_graph_display(self._graph_display), owner=self)

        # ClickFocus: the Tab stop is the card area, after the header
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._setup_ui()
        self._sound_list_populate()
        self.app_state.recordings_changed.connect(self._sound_list_populate)

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        # Left: sound list
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(12, 12, 8, 12)
        title_row = QHBoxLayout()
        self.left_title = QLabel("Sounds")
        title_row.addWidget(self.left_title)
        title_row.addStretch()
        left_layout.addLayout(title_row)
        self.sound_list = QTreeWidget()
        self.sound_list.setAccessibleName("Sounds")
        self.sound_list.setAccessibleDescription("Space plays or pauses a recording")
        self.sound_list.setColumnCount(3)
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

        new_sound_btn = QPushButton("+ New sound")
        new_sound_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        new_sound_btn.setToolTip("Create a new (empty) sound, then add recordings to it")
        new_sound_btn.clicked.connect(self._on_new_sound)
        left_layout.addWidget(new_sound_btn)

        left.setMinimumWidth(280)
        splitter.addWidget(left)

        # Right: a distinct per-sound header panel + scrollable stack of cards
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self._sound_header_build())

        self.cards_scroll = QScrollArea()
        self.cards_scroll.setWidgetResizable(True)
        self.cards_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.cards_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.cards_scroll.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cards_scroll.setObjectName("cardsScroll")
        self.cards_scroll.setAccessibleName("Recordings")
        self.cards_scroll.installEventFilter(self)
        self.cards_container, self.cards_layout, self.message_label = self._cards_container_new()
        self.cards_scroll.setWidget(self.cards_container)
        right_layout.addWidget(self.cards_scroll)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 0)   # left panel keeps its width
        splitter.setStretchFactor(1, 1)   # right side absorbs extra space
        splitter.setSizes([300, 900])

        self._apply_theme_styles()
        self._show_message("Select a sound to review its recordings.")

    def _apply_theme_styles(self):
        t = theme.colors()
        self.left_title.setStyleSheet(components.heading_style("card"))
        self.sound_title.setStyleSheet(components.heading_style("title"))
        self.sound_stats.setStyleSheet(f"color: {t['text_dim']};")
        self.sound_quantity.setStyleSheet(f"color: {t['text_dim']}; margin-top: 2px;")
        # Scope styles to the objects themselves: a selector-less stylesheet on an
        # ancestor silently breaks :checked background-color on descendant buttons.
        self.sound_header.setStyleSheet(
            f"QFrame#soundHeader {{ background-color: {t['toolbar']}; "
            f"border-bottom: 1px solid {t['border']}; }}")
        # Add recording is the headline action - accent-filled, stands apart.
        self.add_recording_btn.setStyleSheet(components.primary_button_style())
        self.message_label.setStyleSheet(f"color: {t['text_dim']};")
        # A wide, always-present scrollbar plus a right-side gutter gives a
        # dedicated place to scroll the page even when waveforms fill the view.
        self.cards_scroll.setStyleSheet(
            f"QScrollBar:vertical {{ width: 16px; background: {t['base']}; }} "
            # transparent until focused, so the ring doesn't shift the cards
            f"QScrollArea#cardsScroll {{ border: 2px solid transparent; }} "
            f"QScrollArea#cardsScroll:focus {{ border: 2px solid {t['focus']}; }}")

    def refresh_theme(self):
        self._apply_theme_styles()
        self.view_bar.refresh_theme()
        # Rebuild cards so plot colors / borders pick up the new theme.
        self._cards_populate(self.sound_list.currentItem())

    def _sound_header_build(self):
        """Per-sound header: title/stats, primary Add recording, view toggles,
        quiet management actions."""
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
        # Same dots menu as each recording card, so managing a sound and
        # managing a take look the same.
        self.menu_btn = components.more_button(
            "Rename, clone, open folder, or delete this sound", "Sound actions",
            self._fill_sound_menu)
        title_row.addWidget(self.menu_btn)
        v.addLayout(title_row)
        self.sound_stats = QLabel("")
        v.addWidget(self.sound_stats)
        self.sound_quantity = QLabel("")
        v.addWidget(self.sound_quantity)

        # Primary action (left, prominent) + view controls (right).
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 10, 0, 0)
        self.add_recording_btn = QPushButton("+ Add recording")
        self.add_recording_btn.setObjectName("primaryAction")
        self.add_recording_btn.setMinimumHeight(34)
        self.add_recording_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.add_recording_btn.setToolTip("Record a new session for this sound - R")
        self.add_recording_btn.clicked.connect(self._on_add_recording)
        actions.addWidget(self.add_recording_btn)
        actions.addStretch()
        # Right of the row above the recordings, beside what it changes, as on
        # Record and Edit.
        self.view_bar = ViewBar()
        self._add_view_options()
        actions.addWidget(self.view_bar)
        v.addLayout(actions)

        return header

    # ---- data ----------------------------------------------------------

    def _sound_list_populate(self):
        # Remember the selected sound by name so an in-place change (a recording
        # added/renamed/deleted, or a sound renamed) keeps focus and rebuilds the
        # right-hand cards instead of leaving a stale view.
        prev_label = self._current_label()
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
            # _cards_populate owns the empty state (header hidden, onboarding
            # panel in the body) - don't paint over it with a plain message.
            self._cards_populate(None)
            return

        # Setting the current item (signals now unblocked) fires the selection
        # handler, which rebuilds the cards.
        target = None
        if prev_label is not None:
            for i in range(count):
                if self.sound_list.topLevelItem(i).data(SOUND_COLUMN, Qt.ItemDataRole.UserRole) == prev_label:
                    target = self.sound_list.topLevelItem(i)
                    break
        if target is None:
            target = self.sound_list.topLevelItem(0)
        # Force a rebuild even when the same row index ends up current.
        self.sound_list.setCurrentItem(None)
        self.sound_list.setCurrentItem(target)

    def _cards_show_selected(self):
        self._cards_populate(self.sound_list.currentItem())

    def _cards_populate(self, item):
        self._audio_graphs_build.cancel()
        self._graph_displays_set.cancel()
        # Cards/container that are being replaced. We build the new view fully,
        # swap it in, and only THEN destroy these - so tearing down the old
        # pyqtgraph scenes can never disturb the layout we're inserting into.
        old_cards = self._cards
        old_container = self.cards_container
        if self._active_card is not None:
            self._active_card.stop()
        self._active_card = None
        self._selected_card = None
        self._cards = []
        try:
            container, layout, message = self._cards_container_new()
            self.cards_container = container
            self.cards_layout = layout
            self.message_label = message

            recordings = []
            if item is None:
                # Every header control is about *a* sound; with none selected
                # hide the panel entirely.
                self.sound_header.setVisible(False)
                self.sound_title.setText("")
                self.sound_stats.setText("")
                self.sound_quantity.setText("")
                self.cards_scroll.setAccessibleName("Recordings")
                message.setVisible(False)
                if self.sound_list.topLevelItemCount() == 0:
                    self._fill_empty_state(layout, self._build_empty_panel(
                        "No sounds yet",
                        "A sound is one noise you can make - a pop, a hiss, a "
                        "cluck. Create the sound first, then record takes of it.",
                        "+ New sound", self._on_new_sound))
                else:
                    message.setVisible(True)
                    message.setText("Select a sound to review its recordings.")
            else:
                self.sound_header.setVisible(True)
                label = item.data(SOUND_COLUMN, Qt.ItemDataRole.UserRole)
                recordings = _newest_first(self.app_state.get_recordings_for_label(label))
                self._sound_header_update(label, recordings)
                if not recordings:
                    message.setVisible(False)
                    self._fill_empty_state(layout, self._build_empty_panel(
                        f"“{label}” has no recordings yet",
                        f"Record a few short takes of this sound. Around "
                        f"{self._MIN_TRAIN_SECONDS}s of detected sound is the "
                        f"minimum to train on; 40s or more trains noticeably better.",
                        self._add_recording_text(label), self._on_add_recording))

            if recordings:
                message.setVisible(False)
                for rec in recordings:
                    base = os.path.splitext(rec["filename"])[0]
                    card = RecordingCard(base, rec["wav_path"], rec["srt_path"])
                    card.set_graph_display(self._graph_display)
                    card.set_normalized(self._normalized)
                    card.set_regions_visible(self._regions_visible)
                    card.playback_started.connect(self._on_card_playback_started)
                    card.picked.connect(self._select_card)
                    card.range_selected.connect(self._on_card_range_selected)
                    card.play_btn.installEventFilter(self)
                    card.playback_failed.connect(self._on_card_playback_failed)
                    card.action.connect(self._on_card_action)
                    self._cards.append(card)
                    layout.insertWidget(layout.count() - 1, card)

            # Atomic swap: the scroll area now owns the fully-built container.
            self.cards_scroll.takeWidget()
            self.cards_scroll.setWidget(container)

            if self._cards:
                # Mark the first card selected (border only, no audio graph
                # build) so the swap is instant, then build the audio graphs
                # in order, selected one first.
                self._mark_selected(self._cards[0])
                self._audio_graphs_build(list(self._cards))
            # Leave focus in the list, so arrowing through sounds keeps working.
            # Hidden, the page has no focus to give
            if self.isVisible() and not self.sound_list.hasFocus():
                self.cards_scroll.setFocus()
        finally:
            # Once the new cards have painted: a built audio graph takes ~10 ms
            # to free, and switching sounds shouldn't wait on the last one's cleanup
            if old_cards or old_container is not None:
                next_tick(lambda: self._cards_destroy(old_cards, old_container))

    def _cards_container_new(self):
        """Create a fresh card container/layout (with a centered message label)."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(20, 12, 24, 12)
        layout.setSpacing(10)
        message = QLabel("")
        message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        message.setStyleSheet(f"color: {theme.colors()['text_dim']};")
        layout.addWidget(message)
        layout.addStretch()
        return container, layout, message

    def _show_message(self, text):
        self.message_label.setText(text)
        self.message_label.setVisible(True)

    # ---- empty states --------------------------------------------------

    _MIN_TRAIN_SECONDS = content.MIN_TRAIN_SECONDS

    @staticmethod
    def _short(label, limit=18):
        """Keep a sound name from stretching a button off the panel."""
        return label if len(label) <= limit else label[:limit - 1] + "…"

    def _add_recording_text(self, label):
        return f"+ Add recording to “{self._short(label)}”"

    def _build_empty_panel(self, title, body, button_text, slot):
        """A centered title/body/action block used by both empty states."""
        return components.EmptyState(title, body, button_text, slot)

    def _fill_empty_state(self, layout, panel):
        components.center_in(layout, panel)

    def _cards_destroy(self, cards, container):
        """Stop and delete replaced cards, only after the new view is installed,
        so pyqtgraph never paints an item whose ViewBox is going away."""
        for card in cards:
            if not sip.isdeleted(card):
                card.cleanup()
        if container is not None and not sip.isdeleted(container):
            container.setParent(None)
            container.deleteLater()

    # ---- selection / playback coordination -----------------------------

    def _sound_header_update(self, label, recordings):
        self.sound_title.setText(label)
        # Name the target on the button itself: "Add recording" alone reads as
        # a free-floating action, and a take always belongs to a sound.
        self.add_recording_btn.setText(self._add_recording_text(label))
        self.add_recording_btn.setToolTip(f"Record a new take for “{label}” - R")
        count = len(recordings)
        recorded_s = sum(wav_duration(r["wav_path"]) for r in recordings)
        detected_ms = self.app_state.get_label_duration_ms(label)
        noun = "recording" if count == 1 else "recordings"
        self.cards_scroll.setAccessibleName(f"{count} {noun} of {label}")
        # Mic summary for the sound as a whole (per-take mic is on the card);
        # absent when the takes all predate the sidecar.
        mics = library_ops.describe_mics(library_ops.mics_for_labels([label]))
        self.sound_stats.setText(
            f"{count} {noun}   ·   {duration_text(recorded_s)} recorded   ·   "
            f"{duration_text(detected_ms / 1000.0)} detected sound"
            + (f"   ·   {mics}" if mics else "")
        )
        # A brand-new sound scoring a red "Not enough" reads as a failure rather
        # than a starting point - the empty-state panel says what to do instead.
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

    def _cards_set_normalized(self, normalized):
        self._normalized = normalized
        for card in self._cards:
            card.set_normalized(normalized)

    def _toggle_normalized(self):
        # Spectrograms are always scaled to each take's loudest bin.
        if self._graph_display == GRAPH_DISPLAY_WAVEFORM:
            self._cards_set_normalized(not self._normalized)

    def _toggle_regions(self):
        self._regions_visible = not self._regions_visible
        for card in self._cards:
            card.set_regions_visible(self._regions_visible)

    def _add_view_options(self):
        m = self.view_bar
        m.add_choice([("Waveform", "S", GRAPH_DISPLAY_WAVEFORM),
                      ("Spectrogram", "S", GRAPH_DISPLAY_SPECTROGRAM)],
                     lambda: self._graph_display, self._cards_set_graph_display)
        m.add_toggle("Normalize", "N", lambda: self._normalized, self._toggle_normalized,
                     lambda: self._graph_display == GRAPH_DISPLAY_WAVEFORM)
        m.add_toggle("Detection", "D",
                     lambda: self._regions_visible, self._toggle_regions)

    def _on_card_playback_started(self, card):
        for other in self._cards:
            if other is not card:
                other.stop()
        self._active_card = card

    def _on_card_range_selected(self, card):
        """One selection on the page at a time."""
        for other in self._cards:
            if other is not card:
                other.deselect()
        # deselect() restarts a card that was playing, which selects it
        self._select_card(card)

    def _on_card_playback_failed(self, message):
        QMessageBox.warning(self, "Playback", message)

    def _mark_selected(self, card):
        """Set the selection highlight only (no audio graph build) - used during a
        rebuild so swapping in the new view never blocks on a plot."""
        if (self._selected_card is not None
                and not sip.isdeleted(self._selected_card)):
            self._selected_card.set_selected(False)
        self._selected_card = card
        card.set_selected(True)

    def _select_card(self, card):
        if card is self._selected_card:
            # Already selected; make sure it's built (a click should show it).
            card.build_audio_graph()
            return
        if self._selected_card is not None:
            self._selected_card.set_selected(False)
        self._selected_card = card
        # A selected card is about to be interacted with - build it now rather
        # than waiting for its turn in the progressive queue.
        card.build_audio_graph()
        card.set_selected(True)

    # ---- keyboard ------------------------------------------------------

    def tab_anchor(self, focused):
        """Tab from the card area starts at the selected card, not the top."""
        if focused is self.cards_scroll and self._selected_card is not None:
            return self._selected_card
        return focused

    def eventFilter(self, obj, event):
        # The card area would scroll on Space and the arrows; the page's keys
        # win. The list and a card's Play button pass on the card keys only
        if event.type() == QEvent.Type.KeyPress and (
                (obj is self.cards_scroll
                 and event.key() not in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab))
                or (obj is not self.cards_scroll and _card_action(event)
                    and not (obj is self.sound_list and _sound_list_keeps(event)))):
            event.accept()
            self.keyPressEvent(event)
            return event.isAccepted()
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        # Letter keys, so Ctrl+R and the like are someone else's
        if not keys.has_no_modifiers(event) and event.key() in (
                Qt.Key.Key_E, Qt.Key.Key_N, Qt.Key.Key_S, Qt.Key.Key_D, Qt.Key.Key_R):
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key.Key_R:
            self._on_add_recording()   # wanted most when there are no cards yet
            return
        if not self._cards:
            super().keyPressEvent(event)
            return
        action = _card_action(event)
        # The list passes up its own keys it has no use for, like Home on the first sound
        if action is not None and not (self.sound_list.hasFocus() and _sound_list_keeps(event)):
            card = self._card_for_keys()
            if card is not None and not (event.isAutoRepeat()
                                         and action not in CARD_ACTIONS_THAT_REPEAT):
                action(card)
            return
        key = event.key()
        target = self._selected_card or self._cards[0]
        if key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self._step_selection(1 if key == Qt.Key.Key_Down else -1)
        elif key == Qt.Key.Key_E:
            target.toggle_expanded()           # expand/collapse (taller) view
        elif key == Qt.Key.Key_N:
            self._toggle_normalized()
            self.view_bar.sync()
        elif key == Qt.Key.Key_S:
            self._toggle_graph_display()       # waveform <-> spectrogram
            self.view_bar.sync()
        elif key == Qt.Key.Key_D:
            self._toggle_regions()             # the blue bands
            self.view_bar.sync()
        else:
            super().keyPressEvent(event)
        # Note: no X/Delete here - deleting a whole recording is deliberate and
        # only via the button/menu, not a single keypress on a read-only view.

    def _card_for_keys(self):
        """The selected card. If it's unreadable, the one playing, else the
        first that can play."""
        card = self._selected_card
        if card is not None and card.playable():
            return card
        playing = self._active_card if self._active_card in self._cards else None
        if playing is not None and playing._playing:
            return playing
        return next((c for c in self._cards if c.playable()), None)

    def keybinding_hint(self):
        return KEYBINDING_HINT

    def _toggle_graph_display(self):
        graph_display = (GRAPH_DISPLAY_SPECTROGRAM if self._graph_display == GRAPH_DISPLAY_WAVEFORM
                         else GRAPH_DISPLAY_WAVEFORM)
        self._cards_set_graph_display(graph_display)

    def _step_selection(self, delta):
        if self._selected_card in self._cards:
            index = self._cards.index(self._selected_card)
        else:
            index = 0
        index = max(0, min(len(self._cards) - 1, index + delta))
        card = self._cards[index]
        self._select_card(card)
        self.cards_scroll.ensureWidgetVisible(card)

    # ---- sound-level management ----------------------------------------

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
        # A right-click menu opens at the pointer, so exec is right here.
        menu = QMenu(self)
        menu.addAction("Add recording…", self._on_add_recording)
        self._fill_sound_menu(menu)
        menu.exec(self.sound_list.viewport().mapToGlobal(pos))

    def _fill_sound_menu(self, menu):
        menu.addAction("Rename…", self._on_rename_sound)
        menu.addAction("Clone…", self._on_clone_sound)
        menu.addAction("Open folder", self._on_open_sound_folder)
        menu.addSeparator()
        menu.addAction("Delete sound", self._on_delete_sound)

    def _prompt_new_sound_name(self):
        """Name prompt for a new sound. Not a bare QInputDialog: *which* noise
        you choose decides how well the model can ever do, and this is the one
        moment the app can say so."""
        t = theme.colors()
        dlg = QDialog(self)
        dlg.setWindowTitle("New sound")
        # Wide enough that the diagram reads and the tips don't fight a scrollbar.
        dlg.setMinimumWidth(760)
        v = QVBoxLayout(dlg)
        v.setContentsMargins(20, 16, 20, 16)
        v.setSpacing(8)

        prompt = QLabel("Name for the new sound")
        prompt.setStyleSheet(f"color: {t['text_bright']}; font-weight: bold;")
        v.addWidget(prompt)

        edit = QLineEdit()
        edit.setPlaceholderText("e.g. pop, cluck, hiss")
        edit.setMinimumWidth(300)
        v.addWidget(edit)

        tips_title = QLabel("Choosing a sound")
        tips_title.setStyleSheet(
            f"color: {t['text_bright']}; font-weight: bold; margin-top: 6px;")
        v.addWidget(tips_title)
        v.addWidget(help_dialog.scrolled(
            help_dialog.topic_content("sounds"), max_height=520))

        row = QHBoxLayout()
        row.setContentsMargins(0, 6, 0, 0)
        row.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setObjectName("primaryAction")
        # setDefault alone isn't enough: the box re-picks a default on show and
        # Cancel wins, so Enter silently cancelled. Take Cancel out of the
        # running and accept straight from the field.
        ok.setDefault(True)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setAutoDefault(False)
        row.addWidget(buttons)
        v.addLayout(row)

        def sync_ok():
            """Ok (and Enter) only work once the field holds a name."""
            ready = bool(edit.text().strip())
            ok.setEnabled(ready)
            ok.setStyleSheet(components.primary_button_style() if ready else "")

        edit.textChanged.connect(sync_ok)
        edit.returnPressed.connect(lambda: dlg.accept() if ok.isEnabled() else None)
        sync_ok()
        edit.setFocus()
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return edit.text()

    def _on_new_sound(self):
        name = self._prompt_new_sound_name()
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
        count = library_ops.sound_recording_count(label)
        body = (f"This permanently deletes the sound '{label}' and its "
                f"{count} recording(s).")
        if confirm_destructive(self, title=f"Delete sound '{label}'?", body=body,
                               confirm_text=label, confirm_label="Delete sound"):
            try:
                self.app_state.delete_sound(label)
            except library_ops.LibraryOpError as exc:
                QMessageBox.warning(self, "Delete failed", str(exc))

    # ---- recording-level management (from card menu) -------------------

    def _on_card_action(self, card, action):
        if action == "delete":
            self._delete_recording(card)
        elif action == "rename":
            self._rename_recording(card)
        elif action == "move":
            self._move_recording(card)
        elif action == "open":
            self._open_recording_folder(card)
        elif action == "edit":
            self._edit_recording(card)

    def _delete_recording(self, card):
        files = library_ops.recording_sibling_files(card.wav_path)
        detail = "\n".join(os.path.basename(f) for f in files)
        name = os.path.basename(card.wav_path)
        if confirm_destructive(
                self, title=f"Delete this recording from “{card.label}”?",
                body=f"This permanently deletes the recording '{name}' from the "
                     f"sound “{card.label}”, along with its detection data.",
                detail=detail, confirm_label="Delete recording"):
            try:
                card.cleanup()
                self.app_state.delete_recording(card.wav_path)
            except library_ops.LibraryOpError as exc:
                self.app_state.recordings_changed.emit()   # redraws the card cleanup blanked
                QMessageBox.warning(self, "Delete failed", str(exc))

    def _rename_recording(self, card):
        old_base = library_ops.recording_base(card.wav_path)
        new, ok = QInputDialog.getText(self, "Rename recording",
                                       "New name (no extension):", text=old_base)
        if not ok:
            return
        try:
            self.app_state.rename_recording(card.wav_path, new)
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Rename failed", str(exc))

    def _move_recording(self, card):
        others = [l for l in self.app_state.get_sound_labels() if l != card.label]
        if not others:
            QMessageBox.information(self, "Move recording",
                                    "There's no other sound to move it to.")
            return
        dest, ok = QInputDialog.getItem(self, "Move recording",
                                        "Move to sound:", others, 0, False)
        if not ok or not dest:
            return
        try:
            self.app_state.move_recording(card.wav_path, dest)
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Move failed", str(exc))

    def _open_recording_folder(self, card):
        try:
            library_ops.open_in_file_manager(card.wav_path)
        except library_ops.LibraryOpError as exc:
            QMessageBox.warning(self, "Couldn't open folder", str(exc))

    # ---- recording / editing (full-screen sub-views) -------------------

    def _on_add_recording(self):
        label = self._current_label()
        if not label:
            # A recording is always a take *of* a sound - create the sound first.
            self._on_new_sound()
            return
        self.record_requested.emit(label)

    def _edit_recording(self, card):
        self.edit_requested.emit(card.wav_path)
