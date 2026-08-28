"""The annotation schema: event-level labels, and the store that persists them.

Stage 1 produces clips. This module defines what a human says *about* a clip, and
it is deliberately not a travel/legal flag. A binary label would throw away the
only thing that makes the call checkable: the rule is about a **count of foot
contacts after the gather**, so the labels record those contacts individually.
That buys three things a binary label cannot:

- the heuristic baseline has something to be right or wrong *about*, event by
  event, instead of only at the end;
- a disagreement between the baseline and the model can be traced to a specific
  missed step rather than a mystery;
- the same labels train a temporal model and evaluate a rule engine.

Every ``frame`` here is an index **within the clip**, where frame 0 is the clip's
first frame. It is never a source-video frame number and never a timestamp. That
only works because Stage 1 guarantees clip frame N is the frame that was
requested (see :mod:`smartref.video`); the whole annotation schema rests on that
guarantee.

The store is append-first: each event is written and flushed to disk as it is
made, so a crashed or killed session keeps everything labelled up to that point.
Undo and relabel are the exceptions -- they rewrite the file atomically, which is
safe because these files stay small.
"""

from __future__ import annotations

import csv
import io
import logging
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

__all__ = [
    "EventType",
    "Foot",
    "AnnotationEvent",
    "AnnotationError",
    "AnnotationStore",
    "ANNOTATION_CSV_FIELDS",
    "MAX_STEPS_AFTER_GATHER",
    "steps_since_gather",
    "sort_events",
    "validate_event",
]

logger = logging.getLogger(__name__)

#: Column order of the annotation CSV. The set of columns *is* the schema
#: version: a file whose header does not match exactly is refused rather than
#: half-read, since a silently-missing column would mean silently-missing labels.
ANNOTATION_CSV_FIELDS = ("clip_id", "event", "frame", "player_id", "foot", "note")

#: Steps allowed after a gather before the play is a traveling violation.
#: Exceeding it is a warning, not an error -- it is precisely the condition the
#: project exists to detect, so the labeller must be able to record it.
MAX_STEPS_AFTER_GATHER = 2


class EventType(str, Enum):
    """The events a labeller marks.

    Deliberately small. These are the three moments the traveling rule turns on:
    when control was gained, each foot contact after it, and which foot the
    player is entitled to pivot on.
    """

    GATHER = "gather"
    STEP = "step"
    PIVOT = "pivot"


class Foot(str, Enum):
    """Which foot an event belongs to.

    Meaningful for steps and pivots, meaningless for a gather. The rule cares:
    landing on one foot first restricts the pivot to that foot, while landing on
    both simultaneously leaves the choice open.
    """

    LEFT = "left"
    RIGHT = "right"


class AnnotationError(RuntimeError):
    """An annotation is invalid, or the annotation file cannot be read."""


@dataclass(frozen=True)
class AnnotationEvent:
    """One labelled event in one clip.

    Frozen so events can be sorted and compared without defensive copying.

    Attributes:
        clip_id: Clip this event belongs to; matches the manifest's ``clip_id``.
        event: What happened.
        frame: Frame index **within the clip**, where 0 is the clip's first
            frame. Never a source-video frame number, never a timestamp.
        player_id: Which player the event belongs to. Free-form so a jersey
            number can be used, but must be non-empty and free of separators.
        foot: Which foot, for steps and pivots. ``None`` for a gather.
        note: Optional free text from the labeller.
    """

    clip_id: str
    event: EventType
    frame: int
    player_id: str
    foot: Foot | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if self.frame < 0:
            raise ValueError(f"frame must be non-negative, got {self.frame}")
        if not self.player_id or not self.player_id.strip():
            raise ValueError("player_id must be a non-empty string")
        # Commas and newlines would survive CSV quoting but make the file
        # painful to read and hand-edit, which is a thing labellers do.
        if any(char in self.player_id for char in ",\n\r"):
            raise ValueError(f"player_id must not contain separators: {self.player_id!r}")

    @property
    def sort_key(self) -> tuple[str, str, int, str]:
        """Order events the way a reviewer reads them: clip, player, then time."""
        return (self.clip_id, self.player_id, self.frame, self.event.value)

    def to_row(self) -> dict[str, str]:
        """Render as a CSV row."""
        return {
            "clip_id": self.clip_id,
            "event": self.event.value,
            "frame": str(self.frame),
            "player_id": self.player_id,
            "foot": self.foot.value if self.foot else "",
            "note": self.note or "",
        }

    @classmethod
    def from_row(cls, row: dict[str, str]) -> AnnotationEvent:
        """Parse one CSV row.

        Raises:
            AnnotationError: on a malformed value, naming the field at fault.
        """
        clip_id = (row.get("clip_id") or "").strip()
        if not clip_id:
            raise AnnotationError("clip_id is empty")

        raw_event = (row.get("event") or "").strip().lower()
        try:
            event = EventType(raw_event)
        except ValueError as exc:
            allowed = ", ".join(e.value for e in EventType)
            raise AnnotationError(
                f"unknown event {raw_event!r}; expected one of: {allowed}"
            ) from exc

        raw_frame = (row.get("frame") or "").strip()
        try:
            frame = int(raw_frame)
        except ValueError as exc:
            raise AnnotationError(f"frame {raw_frame!r} is not an integer") from exc

        raw_foot = (row.get("foot") or "").strip().lower()
        if raw_foot:
            try:
                foot = Foot(raw_foot)
            except ValueError as exc:
                allowed = ", ".join(f.value for f in Foot)
                raise AnnotationError(
                    f"unknown foot {raw_foot!r}; expected blank or one of: {allowed}"
                ) from exc
        else:
            foot = None

        try:
            return cls(
                clip_id=clip_id,
                event=event,
                frame=frame,
                player_id=(row.get("player_id") or "").strip(),
                foot=foot,
                note=(row.get("note") or "").strip() or None,
            )
        except ValueError as exc:
            raise AnnotationError(str(exc)) from exc


def steps_since_gather(
    events: Iterable[AnnotationEvent], *, player_id: str, upto_frame: int
) -> int:
    """Count a player's steps between their most recent gather and ``upto_frame``.

    "Most recent gather" means the latest gather at or before ``upto_frame``. A
    clip can legitimately contain more than one -- a player gathers, dribbles,
    and gathers again -- and only the last one starts the count that matters.

    Returns 0 when the player has no gather at or before ``upto_frame``, since
    there is no count to make.
    """
    player_events = [e for e in events if e.player_id == player_id]

    gather_frames = [
        e.frame
        for e in player_events
        if e.event is EventType.GATHER and e.frame <= upto_frame
    ]
    if not gather_frames:
        return 0
    latest_gather = max(gather_frames)

    return sum(
        1
        for e in player_events
        if e.event is EventType.STEP and latest_gather <= e.frame <= upto_frame
    )


def validate_event(
    event: AnnotationEvent,
    *,
    clip_frame_count: int,
    existing: Sequence[AnnotationEvent],
) -> list[str]:
    """Check an event against the clip and the labels already recorded.

    The split between rejecting and warning is deliberate. Rejections are things
    that would make the data *wrong* -- a frame that does not exist, a step with
    no gather to count from. Warnings are things that are merely *surprising*,
    and the most important one is a third step: that is the violation this
    project detects, so blocking it would make travels unlabellable.

    Args:
        event: The event being recorded.
        clip_frame_count: Frames in the clip, from the manifest.
        existing: Events already recorded for this clip, any player.

    Returns:
        Warning messages. Empty when the event is unremarkable.

    Raises:
        AnnotationError: if the event must not be recorded.
    """
    if not 0 <= event.frame < clip_frame_count:
        raise AnnotationError(
            f"frame {event.frame} is outside clip {event.clip_id}, which has "
            f"{clip_frame_count} frames (valid range 0-{clip_frame_count - 1})"
        )

    if event.event is EventType.GATHER and event.foot is not None:
        raise AnnotationError(
            "a gather has no foot: it is when control of the ball is gained, "
            "not a floor contact"
        )

    same_clip = [e for e in existing if e.clip_id == event.clip_id]

    duplicate = any(
        e.event is event.event
        and e.frame == event.frame
        and e.player_id == event.player_id
        for e in same_clip
    )
    if duplicate:
        raise AnnotationError(
            f"player {event.player_id} already has a {event.event.value} at frame "
            f"{event.frame} in this clip"
        )

    player_events = [e for e in same_clip if e.player_id == event.player_id]
    has_preceding_gather = any(
        e.event is EventType.GATHER and e.frame <= event.frame for e in player_events
    )

    if event.event is EventType.STEP and not has_preceding_gather:
        raise AnnotationError(
            f"player {event.player_id} has no gather at or before frame "
            f"{event.frame}, so there is nothing to count this step from. Mark "
            "the gather first."
        )

    warnings: list[str] = []

    # A pivot without a gather is suspicious rather than impossible -- the
    # labeller may simply be working backwards through the clip -- so it warns
    # where a step rejects.
    if event.event is EventType.PIVOT and not has_preceding_gather:
        warnings.append(
            f"pivot recorded for player {event.player_id} with no gather at or "
            f"before frame {event.frame}"
        )

    if event.event in (EventType.STEP, EventType.PIVOT) and event.foot is None:
        warnings.append(
            f"{event.event.value} recorded with no foot; the rule distinguishes "
            "landing on one foot from landing on both, so the pivot cannot be "
            "checked without it"
        )

    if event.event is EventType.STEP:
        # Include the new step in the count: this is the check that flags the
        # violation condition as it is being labelled.
        count = steps_since_gather(
            [*player_events, event], player_id=event.player_id, upto_frame=event.frame
        )
        if count > MAX_STEPS_AFTER_GATHER:
            warnings.append(
                f"step {count} since the gather for player {event.player_id}; "
                f"more than {MAX_STEPS_AFTER_GATHER} is a traveling violation"
            )

    return warnings


class AnnotationStore:
    """Reads and appends the annotation CSV.

    Normal operation is append-only, with each write flushed through to disk so a
    session that dies keeps everything labelled so far. Undo and relabel rewrite
    the file through a temporary and a rename, so an interrupted rewrite cannot
    truncate the labels.

    The in-memory list mirrors the file's order, which is what makes "undo the
    last thing I did" mean what the labeller expects.
    """

    def __init__(self, path: Path | str, events: list[AnnotationEvent] | None = None):
        self.path = Path(path)
        self._events: list[AnnotationEvent] = list(events or [])

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(self._events)

    @property
    def events(self) -> list[AnnotationEvent]:
        """All events, in file order."""
        return list(self._events)

    @classmethod
    def open(cls, path: Path | str) -> AnnotationStore:
        """Open an annotation file, creating it with a header if it is missing.

        Raises:
            AnnotationError: if the file exists but its header or rows are
                unreadable.
        """
        path = Path(path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(ANNOTATION_CSV_FIELDS))
                writer.writeheader()
            logger.info("created annotation file %s", path)
            return cls(path)

        return cls(path, cls._read(path))

    @staticmethod
    def _read(path: Path) -> list[AnnotationEvent]:
        """Parse an existing annotation file.

        Raises:
            AnnotationError: on a bad header or an unparseable row, naming the
                line so a hand-edited file can be fixed.
        """
        text = path.read_text(encoding="utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))

        if reader.fieldnames is None:
            raise AnnotationError(
                f"{path} is empty; it should at least contain a header row"
            )

        found = {name.strip().lower() for name in reader.fieldnames if name}
        expected = set(ANNOTATION_CSV_FIELDS)
        if found != expected:
            missing = sorted(expected - found)
            extra = sorted(found - expected)
            detail = []
            if missing:
                detail.append(f"missing {missing}")
            if extra:
                detail.append(f"unexpected {extra}")
            raise AnnotationError(
                f"{path} does not match the annotation schema ({'; '.join(detail)}). "
                f"Expected exactly: {list(ANNOTATION_CSV_FIELDS)}"
            )

        events: list[AnnotationEvent] = []
        for line_number, row in enumerate(reader, start=2):  # header is line 1
            normalised = {
                (key or "").strip().lower(): (value or "") for key, value in row.items()
            }
            if not any(v.strip() for v in normalised.values()):
                continue  # blank line, common in hand-edited files
            try:
                events.append(AnnotationEvent.from_row(normalised))
            except AnnotationError as exc:
                raise AnnotationError(f"{path} line {line_number}: {exc}") from exc
        return events

    def events_for_clip(self, clip_id: str) -> list[AnnotationEvent]:
        """Every event recorded for one clip, in file order."""
        return [e for e in self._events if e.clip_id == clip_id]

    def labelled_clip_ids(self) -> set[str]:
        """Clips that already have at least one event.

        This is what resume skips over.
        """
        return {e.clip_id for e in self._events}

    def append(self, event: AnnotationEvent, *, clip_frame_count: int) -> list[str]:
        """Validate an event, then append it to the file immediately.

        The write is flushed and fsynced before returning, so an event the
        labeller has seen accepted is on disk even if the process dies in the
        next instant.

        Returns:
            Warning messages worth showing the labeller.

        Raises:
            AnnotationError: if the event fails validation. Nothing is written.
        """
        warnings = validate_event(
            event, clip_frame_count=clip_frame_count, existing=self._events
        )

        with self.path.open("a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=list(ANNOTATION_CSV_FIELDS)).writerow(
                event.to_row()
            )
            handle.flush()
            os.fsync(handle.fileno())

        self._events.append(event)
        return warnings

    def undo_last(self, clip_id: str) -> AnnotationEvent | None:
        """Remove the most recently appended event for a clip.

        Returns:
            The removed event, or None when the clip has nothing to undo.
        """
        for index in range(len(self._events) - 1, -1, -1):
            if self._events[index].clip_id == clip_id:
                removed = self._events.pop(index)
                self._rewrite()
                return removed
        return None

    def remove_clip(self, clip_id: str) -> int:
        """Drop every event for a clip, so it can be labelled again.

        Returns:
            How many events were removed.
        """
        keep = [e for e in self._events if e.clip_id != clip_id]
        removed = len(self._events) - len(keep)
        if removed:
            self._events = keep
            self._rewrite()
        return removed

    def _rewrite(self) -> None:
        """Rewrite the whole file atomically, preserving event order."""
        temp_path = self.path.with_name(self.path.name + ".tmp")
        with temp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ANNOTATION_CSV_FIELDS))
            writer.writeheader()
            for event in self._events:
                writer.writerow(event.to_row())
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(self.path)

    def summary_for_clip(self, clip_id: str) -> str:
        """One-line summary of a clip's labels, for the review HUD and logs."""
        events = self.events_for_clip(clip_id)
        if not events:
            return "no events"

        by_player: dict[str, list[AnnotationEvent]] = {}
        for event in events:
            by_player.setdefault(event.player_id, []).append(event)

        parts = []
        for player_id in sorted(by_player):
            counts = {kind: 0 for kind in EventType}
            for event in by_player[player_id]:
                counts[event.event] += 1
            parts.append(
                f"P{player_id}: "
                + " ".join(
                    f"{kind.value[0].upper()}x{counts[kind]}"
                    for kind in EventType
                    if counts[kind]
                )
            )
        return "; ".join(parts)


def sort_events(events: Iterable[AnnotationEvent]) -> list[AnnotationEvent]:
    """Sort events into reading order: clip, then player, then frame.

    The file itself stays in append order, since that is what makes undo mean
    "the last thing I did". Sorting is for display and for downstream stages that
    want a clip's events in time order.
    """
    return sorted(events, key=lambda e: e.sort_key)
