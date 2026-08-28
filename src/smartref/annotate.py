"""Interactive frame-by-frame review for labelling clips.

Split the same way Stage 1 was: the parts worth testing are pure, and the
OpenCV window is a thin shell around them.

- :func:`clips_to_annotate` decides what still needs labelling (resume).
- :class:`ClipReviewState` holds where the labeller is and what mode they are
  in, with navigation that cannot leave the clip.
- :func:`handle_command` maps one command onto the state and the store.
- :class:`ClipFrameBuffer` and :func:`run_review_loop` are the I/O shell.

Keys are mapped to a :class:`Command` through :data:`KEYMAP` rather than being
matched inline in the loop, so the keybindings can be tested without a display.

On seeking: the clip is decoded once into memory up front rather than seeking
per frame. ``cv2.CAP_PROP_POS_FRAMES`` is unreliable on long-GOP H.264 -- it can
land on a neighbouring frame -- and a labeller stepping back and forth across a
gather needs frame N to be the same picture every time they land on it. Frames
are held JPEG-encoded at display resolution, which keeps a few hundred frames to
a few tens of megabytes instead of hundreds.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from fractions import Fraction
from pathlib import Path

from .annotations import (
    AnnotationError,
    AnnotationEvent,
    AnnotationStore,
    EventType,
    Foot,
)
from .manifest import ClipManifest, ClipRecord
from .timing import format_timecode

__all__ = [
    "Command",
    "Action",
    "KEYMAP",
    "JUMP_FRAMES",
    "AnnotationRunError",
    "ClipReviewState",
    "ClipFrameBuffer",
    "clips_to_annotate",
    "handle_command",
    "run_annotation_session",
]

logger = logging.getLogger(__name__)

#: Frames moved by the "jump" commands (shift-J / shift-K).
JUMP_FRAMES = 10

#: Default longest edge for the review window. Clips are shown scaled down; the
#: labels are frame indices, so display resolution has no effect on the data.
DEFAULT_MAX_WIDTH = 960


class AnnotationRunError(RuntimeError):
    """A review session cannot start or continue."""


class Command(Enum):
    """One labeller intent, decoupled from the key that produced it."""

    PREV_FRAME = auto()
    NEXT_FRAME = auto()
    PREV_JUMP = auto()
    NEXT_JUMP = auto()
    FIRST_FRAME = auto()
    LAST_FRAME = auto()
    PLAY_PAUSE = auto()
    TAG_GATHER = auto()
    TAG_STEP = auto()
    TAG_PIVOT = auto()
    FOOT_LEFT = auto()
    FOOT_RIGHT = auto()
    FOOT_CLEAR = auto()
    UNDO = auto()
    NEXT_CLIP = auto()
    QUIT = auto()
    TOGGLE_HELP = auto()


class Action(Enum):
    """What the review loop should do after handling a command."""

    CONTINUE = auto()
    NEXT_CLIP = auto()
    QUIT = auto()


#: Key code to command. Letter keys are the documented bindings because they
#: behave identically on every platform; the arrow-key codes below are added as a
#: convenience and differ between OpenCV's GTK, Qt and Win32 backends.
KEYMAP: dict[int, Command] = {
    ord("j"): Command.PREV_FRAME,
    ord("k"): Command.NEXT_FRAME,
    ord("J"): Command.PREV_JUMP,
    ord("K"): Command.NEXT_JUMP,
    ord(","): Command.FIRST_FRAME,
    ord("."): Command.LAST_FRAME,
    ord(" "): Command.PLAY_PAUSE,
    ord("g"): Command.TAG_GATHER,
    ord("s"): Command.TAG_STEP,
    ord("p"): Command.TAG_PIVOT,
    ord("l"): Command.FOOT_LEFT,
    ord("r"): Command.FOOT_RIGHT,
    ord("b"): Command.FOOT_CLEAR,
    ord("u"): Command.UNDO,
    ord("n"): Command.NEXT_CLIP,
    ord("q"): Command.QUIT,
    ord("?"): Command.TOGGLE_HELP,
    ord("h"): Command.TOGGLE_HELP,
}

#: Arrow keys, whose codes depend on the OpenCV GUI backend. Mapped on a
#: best-effort basis: j/k always work, so a missing code here is a convenience
#: lost, not a broken tool.
_ARROW_KEYMAP: dict[int, Command] = {
    65361: Command.PREV_FRAME,  # GTK left
    65363: Command.NEXT_FRAME,  # GTK right
    2424832: Command.PREV_FRAME,  # Win32 left
    2555904: Command.NEXT_FRAME,  # Win32 right
    81: Command.PREV_FRAME,  # Qt left
    83: Command.NEXT_FRAME,  # Qt right
}

#: Player-select keys: '1'..'9' choose the player subsequent tags belong to.
PLAYER_KEYS = {ord(str(digit)): str(digit) for digit in range(1, 10)}

HELP_LINES = (
    "j / k        step back / forward one frame",
    f"J / K        jump {JUMP_FRAMES} frames back / forward",
    ", / .        first / last frame",
    "space        play / pause",
    "g            tag GATHER at this frame",
    "s            tag STEP at this frame (uses active foot)",
    "p            tag PIVOT at this frame (uses active foot)",
    "l / r / b    active foot: left / right / blank",
    "1-9          active player",
    "u            undo last tag in this clip",
    "n            save and go to the next clip",
    "q            save and quit",
    "? or h       toggle this help",
)


def command_for_key(key: int) -> Command | None:
    """Resolve a key code to a command, or None if it is not bound."""
    if key in KEYMAP:
        return KEYMAP[key]
    return _ARROW_KEYMAP.get(key)


@dataclass
class ClipReviewState:
    """Where the labeller is in one clip, and what mode they are in.

    Navigation clamps to the clip rather than wrapping or erroring: a labeller
    holding a step key at the end of a clip should stop there, not jump to the
    beginning or see an exception.

    Attributes:
        clip: The clip being reviewed.
        frame: Current frame index within the clip.
        player_id: Player that new tags are attributed to.
        foot: Foot that new step/pivot tags carry.
        playing: Whether playback is running.
        show_help: Whether the help overlay is visible.
        message: Transient feedback line for the HUD.
    """

    clip: ClipRecord
    frame: int = 0
    player_id: str = "1"
    foot: Foot | None = None
    playing: bool = False
    show_help: bool = False
    message: str = ""

    @property
    def frame_count(self) -> int:
        """Frames in this clip, per the manifest."""
        return self.clip.frame_count

    @property
    def last_frame(self) -> int:
        """Index of the clip's final frame."""
        return self.frame_count - 1

    @property
    def timecode(self) -> str:
        """Position within the clip, using the manifest's exact frame rate.

        Uses Fraction arithmetic throughout: the clip's fps is 30000/1001 for
        broadcast footage, and a float path here would drift the displayed time
        away from the frame index the labeller is actually recording.
        """
        return format_timecode(Fraction(self.frame) / self.clip.fps)

    def goto(self, frame: int) -> None:
        """Move to a frame, clamped into the clip."""
        self.frame = max(0, min(int(frame), self.last_frame))

    def seek(self, delta: int) -> None:
        """Move by a relative number of frames, clamped into the clip."""
        self.goto(self.frame + delta)

    def advance_playback(self) -> bool:
        """Advance one frame during playback.

        Returns:
            True if it advanced; False at the end of the clip, where playback
            stops rather than looping so the labeller can tag the final frames.
        """
        if self.frame >= self.last_frame:
            self.playing = False
            return False
        self.frame += 1
        return True


def clips_to_annotate(
    manifest: ClipManifest,
    store: AnnotationStore,
    *,
    relabel: Sequence[str] | None = None,
) -> list[ClipRecord]:
    """Choose which clips this session should present.

    Without ``relabel``, this is every clip that has no events yet -- which is
    what makes a session resumable: labelling is interrupted, the CSV keeps what
    was done, and the next run picks up at the first unlabelled clip.

    With ``relabel``, it is exactly the named clips, whether or not they have
    events. Their existing events are *not* removed here; the caller does that,
    so a dry inspection stays read-only.

    Raises:
        AnnotationRunError: if a named clip is not in the manifest, since
            silently labelling nothing would look like success.
    """
    if relabel:
        by_id = {clip.clip_id: clip for clip in manifest.clips}
        unknown = [clip_id for clip_id in relabel if clip_id not in by_id]
        if unknown:
            raise AnnotationRunError(
                f"no such clip(s) in the manifest: {', '.join(sorted(unknown))}"
            )
        # Manifest order, not argument order, so a session always runs forwards
        # through the source.
        wanted = set(relabel)
        return [clip for clip in manifest.clips if clip.clip_id in wanted]

    done = store.labelled_clip_ids()
    return [clip for clip in manifest.clips if clip.clip_id not in done]


def handle_command(
    state: ClipReviewState, command: Command, store: AnnotationStore
) -> Action:
    """Apply one command to the review state and the store.

    Rejected tags set a message rather than raising: a labeller pressing 's'
    before marking the gather has made an ordinary mistake, and the tool should
    say so and carry on.

    Returns:
        What the loop should do next.
    """
    if command is Command.QUIT:
        return Action.QUIT
    if command is Command.NEXT_CLIP:
        return Action.NEXT_CLIP

    if command is Command.PREV_FRAME:
        state.playing = False
        state.seek(-1)
    elif command is Command.NEXT_FRAME:
        state.playing = False
        state.seek(1)
    elif command is Command.PREV_JUMP:
        state.playing = False
        state.seek(-JUMP_FRAMES)
    elif command is Command.NEXT_JUMP:
        state.playing = False
        state.seek(JUMP_FRAMES)
    elif command is Command.FIRST_FRAME:
        state.playing = False
        state.goto(0)
    elif command is Command.LAST_FRAME:
        state.playing = False
        state.goto(state.last_frame)
    elif command is Command.PLAY_PAUSE:
        # Restart from the beginning when play is pressed at the very end,
        # rather than toggling into a playback that immediately stops.
        if not state.playing and state.frame >= state.last_frame:
            state.goto(0)
        state.playing = not state.playing
    elif command is Command.TOGGLE_HELP:
        state.show_help = not state.show_help
    elif command is Command.FOOT_LEFT:
        state.foot = Foot.LEFT
        state.message = "active foot: left"
    elif command is Command.FOOT_RIGHT:
        state.foot = Foot.RIGHT
        state.message = "active foot: right"
    elif command is Command.FOOT_CLEAR:
        state.foot = None
        state.message = "active foot: blank"
    elif command is Command.UNDO:
        removed = store.undo_last(state.clip.clip_id)
        state.message = (
            f"undid {removed.event.value} @ frame {removed.frame}"
            if removed
            else "nothing to undo in this clip"
        )
    elif command in (Command.TAG_GATHER, Command.TAG_STEP, Command.TAG_PIVOT):
        _tag(state, command, store)

    return Action.CONTINUE


_TAG_EVENTS = {
    Command.TAG_GATHER: EventType.GATHER,
    Command.TAG_STEP: EventType.STEP,
    Command.TAG_PIVOT: EventType.PIVOT,
}


def _tag(state: ClipReviewState, command: Command, store: AnnotationStore) -> None:
    """Record an event at the current frame, reporting the outcome via the HUD."""
    event_type = _TAG_EVENTS[command]
    # A gather is not a floor contact, so it never carries a foot regardless of
    # the active-foot mode. Sending one would be rejected by validation.
    foot = None if event_type is EventType.GATHER else state.foot

    state.playing = False
    event = AnnotationEvent(
        clip_id=state.clip.clip_id,
        event=event_type,
        frame=state.frame,
        player_id=state.player_id,
        foot=foot,
    )

    try:
        warnings = store.append(event, clip_frame_count=state.clip.frame_count)
    except AnnotationError as exc:
        state.message = f"rejected: {exc}"
        logger.warning("rejected %s at frame %d: %s", event_type.value, state.frame, exc)
        return

    label = event_type.value
    if foot:
        label += f" ({foot.value})"
    state.message = f"tagged {label} @ frame {state.frame} for player {state.player_id}"
    for warning in warnings:
        state.message += f"  |  WARNING: {warning}"
        logger.warning("%s", warning)


class ClipFrameBuffer:
    """A clip decoded once into memory, held JPEG-encoded at display size.

    Random access to any frame is then exact and instant, which per-frame seeking
    on H.264 is not.
    """

    def __init__(self, frames: list[bytes], width: int, height: int):
        self._frames = frames
        self.width = width
        self.height = height

    def __len__(self) -> int:
        return len(self._frames)

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        expected_frames: int | None = None,
        max_width: int = DEFAULT_MAX_WIDTH,
        quality: int = 85,
    ) -> ClipFrameBuffer:
        """Decode a clip into memory.

        Args:
            path: Clip to load.
            expected_frames: Frame count from the manifest. A mismatch is an
                error: the manifest is what every label's frame index is
                validated against, so a clip that disagrees with it would let
                labels point at frames that are not there.
            max_width: Longest edge for display; larger frames are scaled down.
            quality: JPEG quality for the in-memory copy. Display only -- no
                measurement is ever taken from these pixels.

        Raises:
            AnnotationRunError: if the clip cannot be opened, decodes to nothing,
                or disagrees with the manifest's frame count.
        """
        import cv2

        path = Path(path)
        if not path.exists():
            raise AnnotationRunError(f"clip file is missing: {path}")

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise AnnotationRunError(f"could not open clip: {path}")

        frames: list[bytes] = []
        width = height = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                source_height, source_width = frame.shape[:2]
                if source_width > max_width:
                    scale = max_width / source_width
                    frame = cv2.resize(
                        frame,
                        (max_width, max(1, int(round(source_height * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                height, width = frame.shape[:2]
                ok, encoded = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
                )
                if not ok:
                    raise AnnotationRunError(f"failed to encode a frame of {path.name}")
                frames.append(encoded.tobytes())
        finally:
            capture.release()

        if not frames:
            raise AnnotationRunError(f"clip decoded to zero frames: {path}")

        if expected_frames is not None and len(frames) != expected_frames:
            raise AnnotationRunError(
                f"{path.name} holds {len(frames)} frames but the manifest says "
                f"{expected_frames}. Labels are frame indices checked against the "
                "manifest, so this clip cannot be labelled safely. Re-cut it with "
                "'smartref split'."
            )

        return cls(frames, width, height)

    def get(self, index: int):
        """Decode and return one frame as a BGR array."""
        import cv2
        import numpy as np

        if not 0 <= index < len(self._frames):
            raise IndexError(f"frame {index} outside buffer of {len(self._frames)}")
        buffer = np.frombuffer(self._frames[index], dtype=np.uint8)
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


@dataclass
class SessionResult:
    """Outcome of a review session.

    Attributes:
        clips_seen: Clips the labeller opened.
        clips_labelled: Clips that gained at least one event this session.
        events_added: Events recorded this session.
        quit_early: Whether the labeller quit before the last clip.
    """

    clips_seen: int = 0
    clips_labelled: int = 0
    events_added: int = 0
    quit_early: bool = False
    warnings: list[str] = field(default_factory=list)


def run_annotation_session(
    manifest: ClipManifest,
    manifest_path: Path | str,
    store: AnnotationStore,
    clips: Sequence[ClipRecord],
    *,
    max_width: int = DEFAULT_MAX_WIDTH,
    window_name: str = "SmartReferee - annotate",
) -> SessionResult:  # pragma: no cover - needs a display
    """Run the interactive review loop over ``clips``.

    Not covered by tests: it needs a window server. The logic it drives --
    navigation, keybindings, tagging, validation, resume -- is in the pure
    helpers above and is covered there.

    Raises:
        AnnotationRunError: if OpenCV has no GUI support available.
    """
    import cv2

    manifest_dir = Path(manifest_path).parent
    result = SessionResult()

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    except cv2.error as exc:
        raise AnnotationRunError(
            "could not open a window. The annotation tool needs a display and an "
            "OpenCV build with GUI support. Over SSH, forward X11 (ssh -X); in a "
            "container, pass through the display."
        ) from exc

    try:
        for clip in clips:
            before = len(store.events_for_clip(clip.clip_id))
            buffer = ClipFrameBuffer.load(
                manifest_dir / clip.path,
                expected_frames=clip.frame_count,
                max_width=max_width,
            )
            state = ClipReviewState(clip=clip)
            result.clips_seen += 1

            action = _review_one_clip(state, buffer, store, window_name)

            after = len(store.events_for_clip(clip.clip_id))
            result.events_added += after - before
            if after > before:
                result.clips_labelled += 1

            if action is Action.QUIT:
                result.quit_early = clip is not clips[-1]
                break
    finally:
        cv2.destroyAllWindows()

    return result


def _review_one_clip(
    state: ClipReviewState,
    buffer: ClipFrameBuffer,
    store: AnnotationStore,
    window_name: str,
) -> Action:  # pragma: no cover - needs a display
    """Drive one clip until the labeller moves on or quits."""
    import cv2

    # Playback delay from the manifest's exact rate, never a float fps path.
    play_delay_ms = max(1, int(Fraction(1000) / state.clip.fps))

    while True:
        frame = _render(state, buffer, store)
        cv2.imshow(window_name, frame)

        wait = play_delay_ms if state.playing else 20
        key = cv2.waitKeyEx(wait)

        if key == -1:
            if state.playing:
                state.advance_playback()
            continue

        # waitKeyEx returns extended codes for arrows; mask for plain ASCII.
        command = command_for_key(key) or command_for_key(key & 0xFF)
        if command is None:
            player = PLAYER_KEYS.get(key & 0xFF)
            if player is not None:
                state.player_id = player
                state.message = f"active player: {player}"
            continue

        action = handle_command(state, command, store)
        if action is not Action.CONTINUE:
            return action


def _render(
    state: ClipReviewState, buffer: ClipFrameBuffer, store: AnnotationStore
):  # pragma: no cover - needs a display
    """Compose the current frame with its HUD."""
    import cv2
    import numpy as np

    frame = buffer.get(state.frame)
    height, width = frame.shape[:2]

    events = store.events_for_clip(state.clip.clip_id)
    here = [e for e in events if e.frame == state.frame]

    # Header band, drawn over a darkened strip so text stays legible on any
    # footage.
    band = frame[0:58, :].astype(np.int16) // 3
    frame[0:58, :] = band.astype(np.uint8)

    foot = state.foot.value if state.foot else "-"
    cv2.putText(
        frame,
        f"{state.clip.clip_id}   frame {state.frame}/{state.last_frame}   "
        f"{state.timecode}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"player {state.player_id}   foot {foot}   "
        f"{'PLAYING' if state.playing else 'paused'}   "
        f"[{store.summary_for_clip(state.clip.clip_id)}]",
        (10, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 220, 255),
        1,
        cv2.LINE_AA,
    )

    _draw_event_ruler(frame, state, events)

    if here:
        marks = ", ".join(
            f"P{e.player_id} {e.event.value}" + (f"/{e.foot.value}" if e.foot else "")
            for e in here
        )
        cv2.putText(
            frame,
            f">> {marks}",
            (10, height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 255, 80),
            2,
            cv2.LINE_AA,
        )

    if state.message:
        rejected = state.message.startswith("rejected")
        colour = (80, 80, 255) if rejected else (255, 255, 255)
        cv2.putText(
            frame,
            state.message[:110],
            (10, height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            colour,
            1,
            cv2.LINE_AA,
        )

    if state.show_help:
        _draw_help(frame)

    return frame


def _draw_event_ruler(
    frame, state: ClipReviewState, events: Sequence[AnnotationEvent]
) -> None:  # pragma: no cover - needs a display
    """Draw a timeline strip showing where events sit and where we are."""
    import cv2

    height, width = frame.shape[:2]
    top = height - 62
    cv2.rectangle(frame, (0, top), (width, top + 10), (40, 40, 40), -1)

    if state.last_frame <= 0:
        return

    colours = {
        EventType.GATHER: (0, 200, 255),
        EventType.STEP: (80, 255, 80),
        EventType.PIVOT: (255, 160, 60),
    }
    for event in events:
        x = int(event.frame / state.last_frame * (width - 1))
        cv2.line(frame, (x, top), (x, top + 10), colours[event.event], 2)

    cursor = int(state.frame / state.last_frame * (width - 1))
    cv2.line(frame, (cursor, top - 3), (cursor, top + 13), (255, 255, 255), 1)


def _draw_help(frame) -> None:  # pragma: no cover - needs a display
    """Overlay the keybinding reference."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    box_height = min(height - 80, 24 * len(HELP_LINES) + 24)
    overlay = frame[70 : 70 + box_height, 20 : width - 20]
    overlay[:] = (overlay.astype(np.int16) // 4).astype(np.uint8)

    for index, line in enumerate(HELP_LINES):
        y = 70 + 26 + index * 22
        if y > 70 + box_height - 6:
            break
        cv2.putText(
            frame,
            line,
            (36, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
