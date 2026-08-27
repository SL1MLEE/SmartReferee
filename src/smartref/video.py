"""Adapter over the ffmpeg/ffprobe command-line tools.

All subprocess handling lives here so the rest of the package deals in
dataclasses. Two jobs: read a video's true parameters, and cut a frame-exact
sub-clip out of it.

The frame-accuracy problem is the reason this module is careful. The obvious way
to cut a clip is a stream copy (``-c copy``), which is fast because it never
decodes. But a stream copy can only start on a keyframe, so ffmpeg silently moves
the start back to the nearest preceding one -- up to several seconds on broadcast
footage with long GOPs. The clip still plays fine, which is what makes this
dangerous: every annotated frame index in that clip would be offset by an unknown
amount, and nothing would look wrong until the step counter started disagreeing
with the labels for no visible reason.

So cutting re-encodes by default. It costs a few seconds per clip, and it buys an
output whose frame 0 is exactly the frame that was asked for. The cut is then
verified by counting the frames that actually came out, and a mismatch is an
error rather than a warning nobody reads.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .segments import Segment
from .timing import parse_frame_rate, seek_seconds_for_frame

__all__ = [
    "VideoMetadata",
    "FFmpegError",
    "FFmpegNotFoundError",
    "require_ffmpeg",
    "probe_video",
    "count_frames_exact",
    "cut_segment",
    "sha256_file",
]


class FFmpegError(RuntimeError):
    """An ffmpeg or ffprobe invocation failed, or returned something unusable."""


class FFmpegNotFoundError(FFmpegError):
    """The ffmpeg/ffprobe binaries are not on PATH."""


# Long enough for a full decode of a feature-length source, short enough that a
# wedged subprocess fails the run instead of hanging a batch job overnight.
_PROBE_TIMEOUT_SECONDS = 1800
_CUT_TIMEOUT_SECONDS = 1800


def require_ffmpeg() -> None:
    """Check that ffmpeg and ffprobe are callable, with an actionable message.

    Raises:
        FFmpegNotFoundError: if either binary is missing from PATH.
    """
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        raise FFmpegNotFoundError(
            f"{' and '.join(missing)} not found on PATH. Install ffmpeg "
            "(Ubuntu/Debian: 'sudo apt install ffmpeg'; macOS: 'brew install ffmpeg'; "
            "Windows: 'winget install Gyan.FFmpeg') and re-run."
        )


@dataclass(frozen=True)
class VideoMetadata:
    """Everything the pipeline needs to know about a source video.

    Attributes:
        path: Path to the video.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Exact frame rate as a rational. Taken from ffprobe's
            ``r_frame_rate``, the stream's base rate.
        avg_fps: Average frame rate over the file. Differs from ``fps`` on
            variable-frame-rate sources.
        frame_count: Number of frames. May be a container-metadata figure rather
            than a true count -- see ``frame_count_is_exact``.
        duration_seconds: Duration reported by the container.
        codec: Video codec name, for the record.
        frame_count_is_exact: True only when the frames were actually counted by
            decoding, rather than read from metadata or derived from duration.
    """

    path: Path
    width: int
    height: int
    fps: Fraction
    avg_fps: Fraction
    frame_count: int
    duration_seconds: float
    codec: str
    frame_count_is_exact: bool

    @property
    def is_variable_frame_rate(self) -> bool:
        """Whether the base and average frame rates disagree meaningfully.

        Frame-index arithmetic assumes a constant frame rate: with VFR the
        mapping from a timestamp to a frame index is no longer a single
        multiplication, and a timestamp sheet written against a player's clock
        will not line up with pose rows. Phone footage recorded in a variable-rate
        mode is the usual source of this, so self-filmed clips are worth checking
        before they enter the pipeline. The 0.1% tolerance ignores the rounding in
        the container's own average.
        """
        if self.avg_fps <= 0 or self.fps <= 0:
            return False
        ratio = float(self.avg_fps / self.fps)
        return abs(ratio - 1.0) > 0.001

    @property
    def aspect_ratio(self) -> float:
        """Frame aspect ratio."""
        return self.width / self.height if self.height else 0.0

    def describe(self) -> str:
        """One-line summary for logs."""
        exactness = "" if self.frame_count_is_exact else " (from metadata)"
        return (
            f"{self.width}x{self.height} @ {float(self.fps):.3f} fps "
            f"({self.fps.numerator}/{self.fps.denominator}), "
            f"{self.frame_count} frames{exactness}, "
            f"{self.duration_seconds:.2f}s, {self.codec}"
        )


def _run(command: list[str], *, timeout: int, what: str) -> subprocess.CompletedProcess:
    """Run a subprocess, converting any failure into an FFmpegError."""
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise FFmpegNotFoundError(f"{command[0]} not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"{what} timed out after {timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        # ffmpeg's real diagnostic is the last line; the rest is banner noise.
        detail = stderr.splitlines()[-1] if stderr else f"exit code {exc.returncode}"
        raise FFmpegError(f"{what} failed: {detail}") from exc


def probe_video(path: Path | str, *, exact_frame_count: bool = False) -> VideoMetadata:
    """Read a video's parameters with ffprobe.

    Args:
        path: Video file to probe.
        exact_frame_count: Decode the whole file to count frames exactly. Slow --
            roughly real-time divided by decode speed -- but the container's
            ``nb_frames`` is absent or wrong often enough that it is worth paying
            once for a source you are about to cut dozens of clips from.

    Raises:
        FFmpegNotFoundError: if ffprobe is missing.
        FFmpegError: if the file is unreadable, has no video stream, or reports
            an unusable frame rate.
    """
    path = Path(path)
    if not path.exists():
        raise FFmpegError(f"no such video file: {path}")

    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    result = _run(command, timeout=_PROBE_TIMEOUT_SECONDS, what=f"probing {path.name}")

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"ffprobe returned invalid JSON for {path}") from exc

    streams = payload.get("streams") or []
    if not streams:
        raise FFmpegError(f"{path} contains no video stream")
    stream = streams[0]
    fmt = payload.get("format", {})

    try:
        fps = parse_frame_rate(stream.get("r_frame_rate", "0/0"))
    except ValueError as exc:
        raise FFmpegError(f"{path} reports an unusable frame rate: {exc}") from exc

    try:
        avg_fps = parse_frame_rate(stream.get("avg_frame_rate", "0/0"))
    except ValueError:
        # Some containers leave avg_frame_rate at 0/0; fall back to the base rate
        # so the VFR check simply reports "not VFR" rather than failing the probe.
        avg_fps = fps

    width = int(stream.get("width", 0))
    height = int(stream.get("height", 0))
    if width <= 0 or height <= 0:
        raise FFmpegError(f"{path} reports an invalid frame size {width}x{height}")

    duration = _read_duration(stream, fmt)

    if exact_frame_count:
        frame_count = count_frames_exact(path)
        frame_count_is_exact = True
    else:
        frame_count, frame_count_is_exact = _read_frame_count(stream, duration, fps)

    if frame_count <= 0:
        raise FFmpegError(
            f"could not determine a frame count for {path}; "
            "re-run with exact frame counting enabled"
        )

    return VideoMetadata(
        path=path,
        width=width,
        height=height,
        fps=fps,
        avg_fps=avg_fps,
        frame_count=frame_count,
        duration_seconds=duration,
        codec=stream.get("codec_name", "unknown"),
        frame_count_is_exact=frame_count_is_exact,
    )


def _read_duration(stream: dict, fmt: dict) -> float:
    """Pull a duration from the stream, falling back to the container."""
    for source in (stream, fmt):
        raw = source.get("duration")
        if raw in (None, "N/A"):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0.0


def _read_frame_count(stream: dict, duration: float, fps: Fraction) -> tuple[int, bool]:
    """Get a frame count from metadata, else derive one from the duration.

    Returns the count and whether it came from a trustworthy source. A derived
    count is an estimate: it is fine for bounding a shot detector's output, but a
    clip cut near the very end of a file should be validated against a real count.
    """
    raw = stream.get("nb_frames")
    if raw not in (None, "N/A"):
        try:
            count = int(raw)
            if count > 0:
                return count, True
        except (TypeError, ValueError):
            pass

    if duration > 0:
        return int(Fraction(str(duration)) * fps), False
    return 0, False


def count_frames_exact(path: Path | str) -> int:
    """Count a video's frames by decoding it.

    Authoritative but slow. Used to verify a cut, and available for sources whose
    container metadata is missing or untrustworthy.
    """
    path = Path(path)
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "default=nokey=1:noprint_wrappers=1",
        str(path),
    ]
    result = _run(
        command, timeout=_PROBE_TIMEOUT_SECONDS, what=f"counting frames in {path.name}"
    )
    text = result.stdout.strip()
    try:
        return int(text)
    except ValueError as exc:
        raise FFmpegError(
            f"ffprobe returned a non-numeric frame count for {path}: {text!r}"
        ) from exc


def cut_segment(
    source: Path | str,
    destination: Path | str,
    segment: Segment,
    fps: Fraction,
    *,
    crf: int = 18,
    preset: str = "veryfast",
    keep_audio: bool = True,
    verify: bool = True,
    overwrite: bool = True,
) -> int:
    """Cut ``segment`` out of ``source`` into ``destination``, frame-accurately.

    The seek targets the midpoint of the first wanted frame (see
    :func:`smartref.timing.seek_seconds_for_frame`) and ``-frames:v`` bounds the
    output, so the clip contains exactly the requested frames.

    Args:
        source: Video to cut from.
        destination: Output path; parent directories are created.
        segment: Frame range to extract.
        fps: Source frame rate, used to convert the range to a seek time.
        crf: x264 quality, lower is better. The default of 18 is visually
            near-lossless. This is deliberately well above the usual 23: clips are
            re-encoded from already-compressed broadcast footage, and generation
            loss lands hardest on exactly the small fast-moving details that pose
            estimation needs -- a foot at the moment it touches the floor.
        preset: x264 speed/size preset.
        keep_audio: Copy the audio track when the source has one. Worth keeping
            for annotation: a referee's whistle is a strong cue for a labeller
            trying to find the moment of the call.
        verify: Count the output's frames and fail on a mismatch.
        overwrite: Overwrite an existing destination file.

    Returns:
        Number of frames actually written.

    Raises:
        FFmpegError: if the cut fails, or if ``verify`` is set and the output does
            not contain exactly the requested number of frames.
    """
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not overwrite:
        raise FFmpegError(f"{destination} already exists and overwrite is disabled")

    seek = seek_seconds_for_frame(segment.start_frame, fps)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        # Seeking before -i is the fast path: ffmpeg jumps to the preceding
        # keyframe and decodes forward, discarding frames ahead of the target.
        # With re-encoding this stays frame-accurate, unlike a stream copy.
        "-ss",
        f"{seek:.6f}",
        "-i",
        str(source),
        "-frames:v",
        str(segment.frame_count),
        "-map",
        "0:v:0",
    ]
    if keep_audio:
        # The trailing '?' makes the audio stream optional, so silent sources
        # (self-filmed footage often is) do not fail the cut.
        command += ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "128k"]
    else:
        command += ["-an"]

    command += [
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        # yuv420p keeps the clips playable in browsers and annotation tools that
        # reject 4:2:2 or 10-bit output.
        "-pix_fmt",
        "yuv420p",
        str(destination),
    ]

    _run(command, timeout=_CUT_TIMEOUT_SECONDS, what=f"cutting {destination.name}")

    if not destination.exists() or destination.stat().st_size == 0:
        raise FFmpegError(f"cut produced no output at {destination}")

    if not verify:
        return segment.frame_count

    written = count_frames_exact(destination)
    if written != segment.frame_count:
        raise FFmpegError(
            f"frame-accuracy check failed for {destination.name}: requested "
            f"{segment.frame_count} frames [{segment.start_frame}, "
            f"{segment.end_frame}) but the output holds {written}. Annotation "
            "frame indices would not line up with this clip."
        )
    return written


def sha256_file(path: Path | str, *, chunk_size: int = 1 << 20) -> str:
    """Hash a file's bytes, reading in chunks so large videos do not fill memory.

    Recorded in the manifest to pin exactly which source file a set of labels was
    made against.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
