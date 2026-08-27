"""Frame intervals and the pure operations that shape them.

A :class:`Segment` is a half-open frame range ``[start_frame, end_frame)`` on a
source video. Both clip-discovery strategies -- automatic shot detection and a
hand-written timestamp sheet -- produce segments, and the splitter consumes them,
so this module is the seam between "where are the plays" and "cut the video".

Half-open intervals are used throughout for the usual reason: ``len`` is
``end - start`` with no off-by-one, and adjacent segments share a boundary index
without overlapping on it. The functions here are pure integer arithmetic so the
awkward cases -- padding that runs off the end of the video, padding that makes
neighbours collide, zero-length ranges -- are all testable without a video file.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

from .timing import frame_to_seconds

__all__ = [
    "Segment",
    "segments_from_cuts",
    "pad_segments",
    "filter_by_duration",
    "merge_overlapping",
    "total_frames_covered",
]


@dataclass(frozen=True, order=True)
class Segment:
    """A half-open frame interval ``[start_frame, end_frame)`` on a source video.

    Frozen so that segments can be sorted, de-duplicated and safely shared between
    pipeline stages; the transform helpers return new instances.

    Attributes:
        start_frame: First frame included in the segment.
        end_frame: First frame *after* the segment. Must exceed ``start_frame``.
        label: Optional free-text carried through from a timestamp sheet (for
            example a provisional ``travel`` / ``legal`` guess). Ingestion never
            interprets this -- the authoritative label lives in the annotation
            stage -- but preserving it lets a labeller sort clips by hunch.
        note: Optional human note carried through to the manifest.
    """

    start_frame: int
    end_frame: int
    label: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if self.start_frame < 0:
            raise ValueError(f"start_frame must be non-negative, got {self.start_frame}")
        if self.end_frame <= self.start_frame:
            raise ValueError(
                f"end_frame ({self.end_frame}) must be greater than "
                f"start_frame ({self.start_frame}); empty segments are not useful"
            )

    @property
    def frame_count(self) -> int:
        """Number of frames in the segment."""
        return self.end_frame - self.start_frame

    def duration_seconds(self, fps: Fraction) -> Fraction:
        """Exact duration of the segment at ``fps``."""
        return Fraction(self.frame_count) / fps

    def start_seconds(self, fps: Fraction) -> Fraction:
        """Presentation time of the segment's first frame."""
        return frame_to_seconds(self.start_frame, fps)

    def end_seconds(self, fps: Fraction) -> Fraction:
        """Presentation time of the first frame *after* the segment."""
        return frame_to_seconds(self.end_frame, fps)

    def overlaps(self, other: Segment) -> bool:
        """Whether two segments share at least one frame."""
        return self.start_frame < other.end_frame and other.start_frame < self.end_frame

    def clamped(self, *, min_frame: int = 0, max_frame: int | None = None) -> Segment:
        """Return a copy confined to ``[min_frame, max_frame)``.

        Raises:
            ValueError: if clamping would leave nothing behind, which means the
                segment lies entirely outside the video.
        """
        start = max(self.start_frame, min_frame)
        end = self.end_frame if max_frame is None else min(self.end_frame, max_frame)
        if end <= start:
            raise ValueError(
                f"segment [{self.start_frame}, {self.end_frame}) is empty once "
                f"clamped to [{min_frame}, {max_frame})"
            )
        return replace(self, start_frame=start, end_frame=end)


def segments_from_cuts(cut_frames: Sequence[int], total_frames: int) -> list[Segment]:
    """Turn a list of cut points into the segments between them.

    A "cut" is the index of the first frame of a new shot, which is what shot
    detectors report. Cuts at frame 0 or at ``total_frames`` are ignored rather
    than producing empty leading/trailing segments, and duplicates are collapsed,
    so the result is always a clean partition of ``[0, total_frames)``.

    Raises:
        ValueError: if ``total_frames`` is not positive or a cut lies outside it.
    """
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")

    for cut in cut_frames:
        if not 0 <= int(cut) <= total_frames:
            raise ValueError(
                f"cut at frame {cut} lies outside the video [0, {total_frames}]"
            )

    interior = sorted({int(c) for c in cut_frames if 0 < int(c) < total_frames})
    boundaries = [0, *interior, total_frames]
    return [
        Segment(start_frame=start, end_frame=end)
        # Pairs of consecutive boundaries; the offset slice is one shorter by
        # construction, so the length mismatch is intended.
        for start, end in zip(boundaries, boundaries[1:], strict=False)
    ]


def pad_segments(
    segments: Iterable[Segment],
    *,
    pre_frames: int = 0,
    post_frames: int = 0,
    total_frames: int,
    prevent_overlap: bool = True,
) -> list[Segment]:
    """Widen each segment by a handle on either side, staying inside the video.

    Shot detectors cut on the visual transition, which for basketball tends to
    land a beat *after* the moment of interest -- the broadcast cuts once the play
    has resolved. A short handle before the segment recovers the gather, and one
    after it catches the release.

    Args:
        segments: Segments to pad. Order is irrelevant; output is sorted.
        pre_frames: Frames to prepend. Must be non-negative.
        post_frames: Frames to append. Must be non-negative.
        total_frames: Length of the source video; padding is clamped to it.
        prevent_overlap: When true (the default), padding that would make two
            neighbours collide is cut back to the midpoint of their original gap
            instead. This matters beyond tidiness: overlapping clips duplicate
            frames, and two clips sharing frames across a train/test split leak
            the test set into training. Set false only when you intend
            overlapping windows and will group them by source when splitting.

            One consequence worth knowing: segments that were already touching
            have no gap to share, so padding between them is a no-op. Shot
            detection produces exactly such a partition, which means padding
            mostly matters for the timestamp strategy, where hand-marked
            segments have real gaps between them. Padding at the very start and
            end of the video still applies in both cases.

    Returns:
        Padded segments, sorted by start frame.

    Raises:
        ValueError: on negative padding or non-positive ``total_frames``.
    """
    if pre_frames < 0 or post_frames < 0:
        raise ValueError(
            f"padding must be non-negative, got pre={pre_frames} post={post_frames}"
        )
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")

    ordered = sorted(segments)
    padded: list[Segment] = []
    for segment in ordered:
        start = max(0, segment.start_frame - pre_frames)
        end = min(total_frames, segment.end_frame + post_frames)
        padded.append(replace(segment, start_frame=start, end_frame=end))

    if not prevent_overlap:
        return padded

    # Walk neighbours and hand the contested frames back to whichever segment
    # owned them before padding, splitting the gap evenly when both grew into it.
    for i in range(len(padded) - 1):
        left, right = padded[i], padded[i + 1]
        if left.end_frame <= right.start_frame:
            continue

        original_left_end = ordered[i].end_frame
        original_right_start = ordered[i + 1].start_frame
        if original_left_end <= original_right_start:
            # They were disjoint before padding: meet them in the middle of the
            # original gap so neither keeps a frame the other has a claim to.
            boundary = (original_left_end + original_right_start) // 2
        else:
            # They already overlapped in the input, so there is no honest
            # boundary to recover; leave the input's own overlap alone.
            continue

        boundary = max(left.start_frame + 1, min(boundary, right.end_frame - 1))
        padded[i] = replace(left, end_frame=boundary)
        padded[i + 1] = replace(right, start_frame=boundary)

    return padded


def filter_by_duration(
    segments: Iterable[Segment],
    *,
    min_frames: int | None = None,
    max_frames: int | None = None,
) -> list[Segment]:
    """Drop segments outside the given frame-count range.

    Both bounds are inclusive. Shot detection on broadcast footage produces a lot
    of sub-second fragments (graphics stings, crowd cutaways, replay wipes) that
    cannot contain a complete gather-to-release sequence, and a handful of very
    long segments where the detector missed a cut. Neither is worth a labeller's
    time, so filtering here keeps the review queue honest.
    """
    if min_frames is not None and min_frames < 0:
        raise ValueError(f"min_frames must be non-negative, got {min_frames}")
    if min_frames is not None and max_frames is not None and max_frames < min_frames:
        raise ValueError(
            f"max_frames ({max_frames}) must be at least min_frames ({min_frames})"
        )

    kept = []
    for segment in segments:
        if min_frames is not None and segment.frame_count < min_frames:
            continue
        if max_frames is not None and segment.frame_count > max_frames:
            continue
        kept.append(segment)
    return kept


def merge_overlapping(
    segments: Iterable[Segment], *, gap_frames: int = 0
) -> list[Segment]:
    """Merge segments that overlap or sit within ``gap_frames`` of each other.

    Used for hand-written timestamp sheets, where the same play can get entered
    twice from different passes over the footage. Merged segments keep the first
    contributing segment's label and note, since a merge has no basis for
    choosing between conflicting ones.

    Raises:
        ValueError: if ``gap_frames`` is negative.
    """
    if gap_frames < 0:
        raise ValueError(f"gap_frames must be non-negative, got {gap_frames}")

    ordered = sorted(segments)
    if not ordered:
        return []

    merged = [ordered[0]]
    for segment in ordered[1:]:
        current = merged[-1]
        if segment.start_frame - current.end_frame <= gap_frames:
            merged[-1] = replace(
                current, end_frame=max(current.end_frame, segment.end_frame)
            )
        else:
            merged.append(segment)
    return merged


def total_frames_covered(segments: Iterable[Segment]) -> int:
    """Total number of distinct source frames covered, counting overlaps once.

    Reported after a split so the operator can see what fraction of the source
    survived filtering.
    """
    merged = merge_overlapping(segments)
    return sum(segment.frame_count for segment in merged)
