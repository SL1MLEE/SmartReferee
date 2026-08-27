"""Frame-exact conversions between frame indices and wall-clock time.

Every downstream stage of this project keys off *frame indices*: the annotation
schema records the gather frame and each step frame, the pose extractor emits one
keypoint row per frame, and the step counter compares those indices directly. So
the ingestion stage has exactly one hard requirement -- frame N of a clip must be
the frame the labeller saw at frame N -- and everything here exists to protect it.

Two things make that harder than it looks:

Fractional frame rates
    Broadcast NBA footage is 29.97 fps, which is really 30000/1001, not 30. Doing
    the arithmetic in floats at 30.0 drifts by one frame roughly every 33 seconds
    of video. A traveling call turns on whether step two landed 8 or 10 frames
    after the gather, so a silent one-frame drift between a label and the pose
    row it points at is a correctness bug, not a rounding detail. Frame rates are
    therefore carried as :class:`fractions.Fraction` end to end and only collapse
    to float at the ffmpeg command line.

Frame/instant ambiguity
    Frame N occupies the half-open interval ``[N/fps, (N+1)/fps)``. Asking for
    "the time of frame N" is ambiguous at the boundary, and float error can push
    a seek onto either side of it. :func:`seek_seconds_for_frame` resolves this by
    always targeting the midpoint of the interval.

All functions here are pure integer/rational arithmetic with no I/O and no
third-party imports, which makes them the natural place to concentrate the tests.
"""

from __future__ import annotations

import re
from fractions import Fraction

__all__ = [
    "parse_frame_rate",
    "frame_to_seconds",
    "seconds_to_frame",
    "seek_seconds_for_frame",
    "format_timecode",
    "parse_timecode",
    "frames_to_duration_string",
]


# Accepts "1:23.5", "01:23.5", "00:01:23.500", "83.5", "83"
_TIMECODE_RE = re.compile(
    r"""^\s*
    (?:(?P<hours>\d+):)??      # optional HH:  (lazy so "1:23" parses as MM:SS)
    (?:(?P<minutes>\d+):)?     # optional MM:
    (?P<seconds>\d+(?:\.\d+)?) # SS or SS.mmm
    \s*$""",
    re.VERBOSE,
)


def parse_frame_rate(value: str | float | int | Fraction) -> Fraction:
    """Coerce a frame rate into an exact :class:`Fraction`.

    Accepts the rational strings ffprobe emits (``"30000/1001"``), plain numeric
    strings, and numbers. Floats that are within 0.005 of a standard NTSC rate are
    snapped to the exact rational -- ``29.97`` becomes ``30000/1001``, not the
    literal binary expansion of 29.97 -- because a float is almost always a
    rounded display value rather than the true rate.

    Raises:
        ValueError: if the value is unparseable, zero, or negative.
    """
    if isinstance(value, Fraction):
        rate = value
    elif isinstance(value, int):
        rate = Fraction(value)
    elif isinstance(value, float):
        rate = _snap_ntsc(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("frame rate string is empty")
        if "/" in text:
            num_text, _, den_text = text.partition("/")
            try:
                num, den = int(num_text), int(den_text)
            except ValueError as exc:
                raise ValueError(f"malformed rational frame rate: {value!r}") from exc
            if den == 0:
                # ffprobe reports "0/0" for streams whose rate it cannot determine.
                raise ValueError(f"frame rate has zero denominator: {value!r}")
            rate = Fraction(num, den)
        else:
            try:
                rate = _snap_ntsc(float(text))
            except ValueError as exc:
                raise ValueError(f"malformed frame rate: {value!r}") from exc
    else:
        raise TypeError(f"cannot interpret {type(value).__name__} as a frame rate")

    if rate <= 0:
        raise ValueError(f"frame rate must be positive, got {value!r}")
    return rate


# Nominal float -> exact rational, for the rates that actually appear in the wild.
_NTSC_RATES: tuple[tuple[float, Fraction], ...] = (
    (23.976, Fraction(24000, 1001)),
    (29.97, Fraction(30000, 1001)),
    (47.952, Fraction(48000, 1001)),
    (59.94, Fraction(60000, 1001)),
    (119.88, Fraction(120000, 1001)),
)


def _snap_ntsc(value: float, tolerance: float = 0.005) -> Fraction:
    """Map a rounded float rate onto its exact NTSC rational when close enough."""
    for nominal, exact in _NTSC_RATES:
        if abs(value - nominal) <= tolerance:
            return exact
    return Fraction(value).limit_denominator(100000)


def frame_to_seconds(frame: int, fps: Fraction) -> Fraction:
    """Return the presentation time of the *start* of ``frame``, exactly.

    The result is a Fraction so it can be chained without accumulating error.
    Callers that need a float (ffmpeg arguments, display) convert at the edge.
    """
    if frame < 0:
        raise ValueError(f"frame index must be non-negative, got {frame}")
    return Fraction(frame) / fps


def seconds_to_frame(seconds: float | Fraction, fps: Fraction) -> int:
    """Return the index of the frame being displayed at ``seconds``.

    Floors, because frame N covers ``[N/fps, (N+1)/fps)``: the instant 1.999/30
    is still showing frame 59, not frame 60. Float inputs are converted exactly
    before flooring so a value like ``2.0`` cannot land on frame 59 through
    binary representation error.
    """
    exact = seconds if isinstance(seconds, Fraction) else Fraction(str(seconds))
    if exact < 0:
        raise ValueError(f"time must be non-negative, got {seconds}")
    return int(exact * fps)


def seek_seconds_for_frame(frame: int, fps: Fraction) -> float:
    """Return an ffmpeg seek target that makes ``frame`` the first frame kept.

    ffmpeg keeps frames whose presentation timestamp is ``>= target``. Two
    consequences, both of which have to be respected or the clip comes out
    shifted by one:

    - The target must be **at or below** ``frame/fps``. Aiming at the middle of
      the wanted frame's own display interval discards it, because its timestamp
      sits below the target.
    - The target must be **above** ``(frame - 1)/fps``, or the previous frame
      comes along too.

    Aiming at the exact boundary ``frame/fps`` satisfies both only in theory: the
    boundary is exactly representable as a float just when fps divides evenly, so
    at 29.97 the value can land a hair above and drop the frame. Targeting half a
    frame *before* the boundary sits in the middle of the legal window, which no
    plausible float error can escape.

    Frame 0 has no predecessor, so its target clamps to zero.
    """
    target = (Fraction(frame) - Fraction(1, 2)) / fps
    return float(max(target, Fraction(0)))


def format_timecode(seconds: float | Fraction, *, decimals: int = 3) -> str:
    """Format seconds as ``HH:MM:SS.mmm`` for logs, filenames and CSV round-trips."""
    exact = seconds if isinstance(seconds, Fraction) else Fraction(str(seconds))
    if exact < 0:
        raise ValueError(f"time must be non-negative, got {seconds}")

    scale = 10**decimals
    # Round to the requested precision first so 59.9999 -> 1:00.000, not 0:59.1000.
    ticks = int(exact * scale + Fraction(1, 2))
    whole, frac = divmod(ticks, scale)
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)

    if decimals:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{frac:0{decimals}d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_timecode(text: str) -> Fraction:
    """Parse a human-written timestamp into exact seconds.

    Accepts ``HH:MM:SS.mmm``, ``MM:SS.mmm`` and bare seconds, because a solo
    labeller scrubbing a video player will write whichever the player shows.
    Returns a Fraction so the value survives conversion to a frame index without
    a rounding step.

    Raises:
        ValueError: on unparseable input, or minutes/seconds outside 0-59.
    """
    if not isinstance(text, str):
        raise TypeError(f"timecode must be a string, got {type(text).__name__}")

    match = _TIMECODE_RE.match(text)
    if match is None:
        raise ValueError(
            f"cannot parse timecode {text!r}; expected HH:MM:SS.mmm, MM:SS.mmm or seconds"
        )

    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = Fraction(match.group("seconds"))

    # Only enforce the 0-59 range on components that have a larger unit above
    # them; a bare "83.5" legitimately means 83.5 seconds.
    if match.group("minutes") is not None and minutes > 59:
        raise ValueError(f"minutes out of range in {text!r}")
    if (match.group("minutes") or match.group("hours")) and seconds >= 60:
        raise ValueError(f"seconds out of range in {text!r}")

    return hours * 3600 + minutes * 60 + seconds


def frames_to_duration_string(frame_count: int, fps: Fraction) -> str:
    """Render a frame count as a short ``1.23s`` duration, for log lines."""
    return f"{float(Fraction(frame_count) / fps):.2f}s"
