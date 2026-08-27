"""Two ways to find the segments worth cutting out of a source video.

``scene``
    Automatic shot-boundary detection via PySceneDetect. Fast, needs no input,
    and is wrong in a specific way worth being explicit about: **a shot boundary
    is not a play boundary.** Broadcast basketball cuts to replays, the bench, the
    crowd and the scorer's table, so one play can span several shots; and
    conversely a whole possession -- gather, steps, whistle -- usually sits inside
    a single continuous shot with no cut anywhere near the moment of interest.
    Shot detection cannot find the thing this project cares about.

    What it is good for is carving a long recording into reviewable chunks and
    throwing away the obvious non-basketball. Treat its output as a work queue,
    not as labels.

``timestamps``
    A hand-written CSV of start/end times. This is what actually produces the
    play-level clips, and the intended workflow is to bootstrap it from the
    detector rather than typing it from scratch:

    1. ``smartref split --strategy scene --export-segments segments.csv --dry-run``
    2. Open ``segments.csv``, scrub the source, fix the boundaries, delete the
       cutaways, mark provisional labels.
    3. ``smartref split --strategy timestamps --segments segments.csv``

    Step 2 is the only part that needs a human, and it is much faster to correct
    a rough boundary than to find one from a blank sheet.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterable, Sequence
from fractions import Fraction
from pathlib import Path

from .segments import Segment, segments_from_cuts
from .timing import format_timecode, parse_timecode, seconds_to_frame

__all__ = [
    "SegmentSourceError",
    "detect_scene_segments",
    "load_timestamp_segments",
    "write_segments_csv",
    "SEGMENT_CSV_FIELDS",
]

logger = logging.getLogger(__name__)

#: Column order for the review CSV. ``start_frame``/``end_frame`` are the exact
#: values; ``start``/``end`` are the human-editable timecode view of the same
#: instants. See :func:`load_timestamp_segments` for how a conflict is resolved.
SEGMENT_CSV_FIELDS = (
    "start",
    "end",
    "start_frame",
    "end_frame",
    "duration_s",
    "label",
    "note",
)

#: A timecode and a frame index are treated as agreeing when they are within this
#: many frames of each other, absorbing the rounding in a millisecond timecode.
_TIMECODE_FRAME_TOLERANCE = 1


class SegmentSourceError(RuntimeError):
    """A segment source could not be read, or contains unusable rows."""


def detect_scene_segments(
    video_path: Path | str,
    *,
    total_frames: int,
    threshold: float = 27.0,
    min_scene_len_frames: int = 15,
    adaptive: bool = False,
    show_progress: bool = True,
) -> list[Segment]:
    """Find shot boundaries and return the segments between them.

    Args:
        video_path: Video to analyse.
        total_frames: Source length, used to bound the final segment. The
            detector's own frame count can differ from ffprobe's by a frame or
            two at the end of a file; making ffprobe authoritative keeps segment
            indices consistent with everything else in the pipeline.
        threshold: Content-detector sensitivity. Lower cuts more eagerly. The
            default of 27 is PySceneDetect's; broadcast basketball tends to want
            a slightly higher value, because fast camera pans across a bright
            court produce frame-to-frame changes as large as some real cuts.
        min_scene_len_frames: Shortest shot the detector will emit. At 30 fps the
            default of 15 is half a second, which suppresses the flash frames in
            replay wipes and score-bug animations.
        adaptive: Use :class:`AdaptiveDetector`, which scores each frame against a
            rolling window instead of a fixed threshold. More robust to the
            overall brightness changes that come with arena lighting and camera
            angle switches, at some cost in speed.
        show_progress: Draw PySceneDetect's progress bar.

    Returns:
        Segments partitioning ``[0, total_frames)``, in source order.

    Raises:
        SegmentSourceError: if PySceneDetect is not installed or the video cannot
            be opened.
    """
    try:
        from scenedetect import AdaptiveDetector, ContentDetector, detect
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise SegmentSourceError(
            "scene detection needs PySceneDetect; install the project's "
            "dependencies with 'pip install -e .'"
        ) from exc

    detector = (
        AdaptiveDetector(min_scene_len=min_scene_len_frames)
        if adaptive
        else ContentDetector(threshold=threshold, min_scene_len=min_scene_len_frames)
    )

    logger.info(
        "detecting shots in %s (%s, threshold=%s, min_scene_len=%d frames)",
        Path(video_path).name,
        "adaptive" if adaptive else "content",
        "n/a" if adaptive else threshold,
        min_scene_len_frames,
    )

    try:
        scenes = detect(str(video_path), detector, show_progress=show_progress)
    except Exception as exc:  # PySceneDetect raises a range of backend errors
        raise SegmentSourceError(f"shot detection failed on {video_path}: {exc}") from exc

    # Rebuild segments from the cut points rather than trusting the scene list's
    # own end frames, so the result is guaranteed to partition exactly the frame
    # range the rest of the pipeline believes the video has.
    cut_frames = [
        start.get_frames() for start, _ in scenes if 0 < start.get_frames() < total_frames
    ]
    segments = segments_from_cuts(cut_frames, total_frames)
    logger.info("found %d shot(s)", len(segments))
    return segments


def load_timestamp_segments(
    csv_path: Path | str,
    *,
    fps: Fraction,
    total_frames: int,
) -> list[Segment]:
    """Read segments from a hand-written or hand-corrected CSV.

    Recognised columns (header row required, order irrelevant):

    ``start``, ``end``
        Timecodes -- ``HH:MM:SS.mmm``, ``MM:SS.mmm`` or bare seconds.
    ``start_frame``, ``end_frame``
        Exact frame indices. ``end_frame`` is exclusive.
    ``label``, ``note``
        Optional free text, carried into the manifest.

    Either the timecode pair or the frame pair must be present. When a row has
    both -- which is what :func:`write_segments_csv` produces -- the frame index
    is used, because it is exact. But if the timecode disagrees with the frame
    index by more than a frame, that means a human edited the timecode column
    after the file was exported, so the edit wins. This keeps the round trip
    lossless while still letting someone fix a boundary by typing the timestamp
    their video player shows them.

    Rows whose end is at or before their start are rejected with the offending
    line number, rather than being skipped silently.

    Args:
        csv_path: CSV file to read.
        fps: Source frame rate, for converting timecodes to frame indices.
        total_frames: Source length; segments are clamped to it, and a row
            starting past the end of the video is an error.

    Raises:
        SegmentSourceError: if the file is missing, has no usable columns, or
            contains an invalid row.
    """
    csv_path = Path(csv_path)
    try:
        text = csv_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise SegmentSourceError(f"no segment file at {csv_path}") from exc

    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        raise SegmentSourceError(f"{csv_path} is empty; expected a CSV header row")

    fields = {name.strip().lower() for name in reader.fieldnames if name}
    has_timecodes = {"start", "end"} <= fields
    has_frames = {"start_frame", "end_frame"} <= fields
    if not (has_timecodes or has_frames):
        raise SegmentSourceError(
            f"{csv_path} needs either 'start' and 'end' columns or 'start_frame' "
            f"and 'end_frame' columns; found: {sorted(fields)}"
        )

    segments: list[Segment] = []
    for line_number, row in enumerate(reader, start=2):  # header is line 1
        normalised = {
            (key or "").strip().lower(): (value or "").strip()
            for key, value in row.items()
        }
        if not any(normalised.values()):
            continue  # blank line, common in hand-edited files

        try:
            start_frame, end_frame = _resolve_row_frames(normalised, fps=fps)
        except ValueError as exc:
            raise SegmentSourceError(f"{csv_path} line {line_number}: {exc}") from exc

        if start_frame >= total_frames:
            raise SegmentSourceError(
                f"{csv_path} line {line_number}: starts at frame {start_frame}, "
                f"past the end of a {total_frames}-frame video"
            )
        if end_frame > total_frames:
            logger.warning(
                "%s line %d: end frame %d is past the end of the video; clamping to %d",
                csv_path.name,
                line_number,
                end_frame,
                total_frames,
            )
            end_frame = total_frames

        try:
            segments.append(
                Segment(
                    start_frame=start_frame,
                    end_frame=end_frame,
                    label=normalised.get("label") or None,
                    note=normalised.get("note") or None,
                )
            )
        except ValueError as exc:
            raise SegmentSourceError(f"{csv_path} line {line_number}: {exc}") from exc

    if not segments:
        raise SegmentSourceError(f"{csv_path} contains no segment rows")

    logger.info("loaded %d segment(s) from %s", len(segments), csv_path.name)
    return sorted(segments)


def _resolve_row_frames(row: dict[str, str], *, fps: Fraction) -> tuple[int, int]:
    """Work out one row's frame range, reconciling timecode and frame columns.

    Raises:
        ValueError: if neither pair of columns is usable, or a value is malformed.
    """
    frame_pair = _parse_frame_columns(row)
    timecode_pair = _parse_timecode_columns(row, fps=fps)

    if frame_pair is None and timecode_pair is None:
        raise ValueError("row has neither a usable timecode pair nor a frame pair")
    if frame_pair is None:
        return timecode_pair  # type: ignore[return-value]
    if timecode_pair is None:
        return frame_pair

    # Both present: the frame columns are exact, so prefer them -- unless the
    # timecode has drifted away from them, which means it was edited by hand.
    start_drift = abs(timecode_pair[0] - frame_pair[0])
    end_drift = abs(timecode_pair[1] - frame_pair[1])
    if max(start_drift, end_drift) > _TIMECODE_FRAME_TOLERANCE:
        return timecode_pair
    return frame_pair


def _parse_frame_columns(row: dict[str, str]) -> tuple[int, int] | None:
    """Parse ``start_frame``/``end_frame``, or return None when absent."""
    start_text, end_text = row.get("start_frame", ""), row.get("end_frame", "")
    if not start_text or not end_text:
        return None
    try:
        start, end = int(start_text), int(end_text)
    except ValueError as exc:
        raise ValueError(
            f"malformed frame index ({start_text!r}, {end_text!r}): {exc}"
        ) from exc
    if start < 0:
        raise ValueError(f"start_frame must be non-negative, got {start}")
    if end <= start:
        raise ValueError(f"end_frame ({end}) must be greater than start_frame ({start})")
    return start, end


def _parse_timecode_columns(
    row: dict[str, str], *, fps: Fraction
) -> tuple[int, int] | None:
    """Parse ``start``/``end`` timecodes to frames, or return None when absent."""
    start_text, end_text = row.get("start", ""), row.get("end", "")
    if not start_text or not end_text:
        return None
    try:
        start_seconds = parse_timecode(start_text)
        end_seconds = parse_timecode(end_text)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    if end_seconds <= start_seconds:
        raise ValueError(f"end ({end_text}) must be after start ({start_text})")

    start_frame = seconds_to_frame(start_seconds, fps)
    # The end timecode names the first instant *after* the segment, and
    # seconds_to_frame floors, so this yields the exclusive end index directly.
    end_frame = seconds_to_frame(end_seconds, fps)
    if end_frame <= start_frame:
        # Sub-frame range: keep at least one frame so the row is not silently lost.
        end_frame = start_frame + 1
    return start_frame, end_frame


def write_segments_csv(
    path: Path | str,
    segments: Iterable[Segment],
    *,
    fps: Fraction,
) -> Path:
    """Write segments to the review CSV, for hand-correction before cutting.

    Emits both the exact frame indices and their timecode view, so the file can
    be re-read losslessly or edited by timecode. See
    :func:`load_timestamp_segments` for the reconciliation rule.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ordered: Sequence[Segment] = sorted(segments)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SEGMENT_CSV_FIELDS))
        writer.writeheader()
        for segment in ordered:
            writer.writerow(
                {
                    "start": format_timecode(segment.start_seconds(fps)),
                    "end": format_timecode(segment.end_seconds(fps)),
                    "start_frame": segment.start_frame,
                    "end_frame": segment.end_frame,
                    "duration_s": f"{float(segment.duration_seconds(fps)):.3f}",
                    "label": segment.label or "",
                    "note": segment.note or "",
                }
            )
    # Debug, not info: the CLI reports this to the user itself, and a library
    # function duplicating that would print it twice.
    logger.debug("wrote %d segment(s) to %s", len(ordered), path)
    return path
