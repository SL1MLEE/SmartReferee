"""Orchestration: source video in, clips plus a manifest out.

The stage is deliberately split into discovery and cutting. Discovery is cheap
and repeatable; cutting is slow and writes to disk. Keeping them separate is what
makes ``--dry-run`` and ``--export-segments`` possible, and those are what turn
the detector's rough guesses into a hand-corrected timestamp sheet without
re-encoding anything.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .manifest import ClipManifest, ClipRecord, make_clip_id
from .segments import Segment, filter_by_duration, pad_segments, total_frames_covered
from .strategies import (
    SegmentSourceError,
    detect_scene_segments,
    load_timestamp_segments,
)
from .timing import frames_to_duration_string
from .video import (
    FFmpegError,
    VideoMetadata,
    cut_segment,
    probe_video,
    require_ffmpeg,
    sha256_file,
)

__all__ = [
    "SplitConfig",
    "SplitError",
    "SplitReport",
    "discover_segments",
    "cut_segments",
    "split_video",
]

logger = logging.getLogger(__name__)


class SplitError(RuntimeError):
    """A split run could not be completed."""


@dataclass
class SplitConfig:
    """Settings for one split run.

    Grouped into what to find, how to shape it, and how to encode it. The whole
    object is recorded in the manifest, so a clip set can always be traced back to
    the settings that produced it.

    Attributes:
        strategy: ``"scene"`` for shot detection, ``"timestamps"`` for a CSV.
        threshold: Content-detector sensitivity (``scene`` only).
        min_scene_len_frames: Shortest shot the detector emits (``scene`` only).
        adaptive: Use the adaptive detector (``scene`` only).
        segments_csv: Segment CSV to read (``timestamps`` only).
        pad_pre_frames: Handle prepended to each segment.
        pad_post_frames: Handle appended to each segment.
        min_clip_frames: Drop clips shorter than this.
        max_clip_frames: Drop clips longer than this.
        crf: x264 quality for the output clips.
        preset: x264 speed preset.
        keep_audio: Keep the source's audio track in each clip.
        verify: Confirm each clip's frame count after cutting.
        continue_on_error: Keep going when a single clip fails to cut.
    """

    strategy: str = "scene"

    threshold: float = 27.0
    min_scene_len_frames: int = 15
    adaptive: bool = False

    segments_csv: Path | None = None

    pad_pre_frames: int = 0
    pad_post_frames: int = 0
    min_clip_frames: int | None = None
    max_clip_frames: int | None = None

    crf: int = 18
    preset: str = "veryfast"
    keep_audio: bool = True
    verify: bool = True
    continue_on_error: bool = True

    def validate(self) -> None:
        """Check the settings are self-consistent.

        Raises:
            SplitError: on an unknown strategy, a missing required option, or an
                out-of-range value.
        """
        if self.strategy not in ("scene", "timestamps"):
            raise SplitError(
                f"unknown strategy {self.strategy!r}; expected 'scene' or 'timestamps'"
            )
        if self.strategy == "timestamps" and self.segments_csv is None:
            raise SplitError("the 'timestamps' strategy needs a segment CSV")
        if not 0 <= self.crf <= 51:
            raise SplitError(f"crf must be between 0 and 51, got {self.crf}")
        if self.pad_pre_frames < 0 or self.pad_post_frames < 0:
            raise SplitError("padding must be non-negative")
        if self.min_scene_len_frames < 1:
            raise SplitError(
                "min_scene_len_frames must be at least 1, got "
                f"{self.min_scene_len_frames}"
            )

    def to_params(self) -> dict[str, Any]:
        """Render the run's settings for the manifest's provenance block."""
        params: dict[str, Any] = {
            "strategy": self.strategy,
            "pad_pre_frames": self.pad_pre_frames,
            "pad_post_frames": self.pad_post_frames,
            "min_clip_frames": self.min_clip_frames,
            "max_clip_frames": self.max_clip_frames,
            "crf": self.crf,
            "preset": self.preset,
            "keep_audio": self.keep_audio,
        }
        if self.strategy == "scene":
            params.update(
                {
                    "detector": "adaptive" if self.adaptive else "content",
                    "threshold": None if self.adaptive else self.threshold,
                    "min_scene_len_frames": self.min_scene_len_frames,
                }
            )
        else:
            params["segments_csv"] = str(self.segments_csv) if self.segments_csv else None
        return params


@dataclass
class SplitReport:
    """Outcome of a cutting run.

    Attributes:
        manifest: Manifest describing the clips that were written.
        failures: ``(segment, reason)`` for each clip that could not be cut.
    """

    manifest: ClipManifest
    failures: list[tuple[Segment, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether every requested clip was written and verified."""
        return not self.failures and not self.manifest.inaccurate_clips()


def discover_segments(
    source: Path | str,
    metadata: VideoMetadata,
    config: SplitConfig,
    *,
    show_progress: bool = True,
) -> list[Segment]:
    """Find candidate segments, then pad and filter them.

    Padding runs before duration filtering so the thresholds apply to the clips
    that will actually be written, not to the raw detector output.

    Raises:
        SplitError: if the configured strategy cannot produce segments.
    """
    config.validate()

    if config.strategy == "scene":
        try:
            segments = detect_scene_segments(
                source,
                total_frames=metadata.frame_count,
                threshold=config.threshold,
                min_scene_len_frames=config.min_scene_len_frames,
                adaptive=config.adaptive,
                show_progress=show_progress,
            )
        except SegmentSourceError as exc:
            raise SplitError(str(exc)) from exc
    else:
        assert config.segments_csv is not None  # guaranteed by validate()
        try:
            segments = load_timestamp_segments(
                config.segments_csv,
                fps=metadata.fps,
                total_frames=metadata.frame_count,
            )
        except SegmentSourceError as exc:
            raise SplitError(str(exc)) from exc

    found = len(segments)

    if config.pad_pre_frames or config.pad_post_frames:
        segments = pad_segments(
            segments,
            pre_frames=config.pad_pre_frames,
            post_frames=config.pad_post_frames,
            total_frames=metadata.frame_count,
        )

    if config.min_clip_frames is not None or config.max_clip_frames is not None:
        kept = filter_by_duration(
            segments,
            min_frames=config.min_clip_frames,
            max_frames=config.max_clip_frames,
        )
        if len(kept) < len(segments):
            logger.info(
                "duration filter dropped %d of %d segment(s)",
                len(segments) - len(kept),
                len(segments),
            )
        segments = kept

    if not segments:
        raise SplitError(
            f"no segments survived filtering ({found} found before filters). "
            "Loosen --min-clip-seconds/--max-clip-seconds, or lower --threshold."
        )

    coverage = total_frames_covered(segments) / metadata.frame_count
    logger.info(
        "%d segment(s) to cut, covering %.1f%% of the source",
        len(segments),
        coverage * 100,
    )
    return segments


def cut_segments(
    source: Path | str,
    metadata: VideoMetadata,
    segments: Sequence[Segment],
    output_dir: Path | str,
    config: SplitConfig,
    *,
    source_sha256: str | None = None,
) -> SplitReport:
    """Cut each segment to its own file and build the manifest.

    A clip that fails to cut does not abort the run when
    ``config.continue_on_error`` is set; failures are collected and returned so
    the caller can report them and exit non-zero. Losing one clip out of fifty
    should not cost the other forty-nine.

    Args:
        source: Source video.
        metadata: Its probed parameters.
        segments: Frame ranges to extract.
        output_dir: Directory for the clips; created if absent.
        config: Encoding and error-handling settings.
        source_sha256: Precomputed source hash, to avoid re-reading a large file.

    Returns:
        A report holding the manifest and any per-clip failures.
    """
    source = Path(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if source_sha256 is None:
        logger.info("hashing %s for provenance", source.name)
        source_sha256 = sha256_file(source)

    manifest = ClipManifest(
        source_video=str(source),
        source_sha256=source_sha256,
        fps=metadata.fps,
        source_frame_count=metadata.frame_count,
        strategy=config.strategy,
        strategy_params=config.to_params(),
    )
    failures: list[tuple[Segment, str]] = []

    for index, segment in enumerate(segments, start=1):
        clip_id = make_clip_id(source.stem, segment.start_frame, segment.end_frame)
        destination = output_dir / f"{clip_id}.mp4"

        logger.info(
            "[%d/%d] %s  frames %d-%d  (%s)",
            index,
            len(segments),
            clip_id,
            segment.start_frame,
            segment.end_frame,
            frames_to_duration_string(segment.frame_count, metadata.fps),
        )

        try:
            written = cut_segment(
                source,
                destination,
                segment,
                metadata.fps,
                crf=config.crf,
                preset=config.preset,
                keep_audio=config.keep_audio,
                verify=config.verify,
            )
        except FFmpegError as exc:
            logger.error("  failed: %s", exc)
            failures.append((segment, str(exc)))
            if not config.continue_on_error:
                raise SplitError(f"cutting {clip_id} failed: {exc}") from exc
            continue

        manifest.clips.append(
            ClipRecord(
                clip_id=clip_id,
                # Relative to the manifest, which is written alongside the clips,
                # so the whole data directory stays movable.
                path=destination.name,
                source_video=str(source),
                source_sha256=source_sha256,
                source_start_frame=segment.start_frame,
                source_end_frame=segment.end_frame,
                frame_count=written,
                fps=metadata.fps,
                width=metadata.width,
                height=metadata.height,
                strategy=config.strategy,
                provisional_label=segment.label,
                note=segment.note,
            )
        )

    return SplitReport(manifest=manifest, failures=failures)


def split_video(
    source: Path | str,
    output_dir: Path | str,
    config: SplitConfig,
    *,
    show_progress: bool = True,
) -> SplitReport:
    """Run the whole ingestion stage: probe, discover, cut, write the manifest.

    Raises:
        SplitError: if ffmpeg is unavailable, the source cannot be probed, or no
            segments survive filtering.
    """
    source = Path(source)
    output_dir = Path(output_dir)

    require_ffmpeg()
    config.validate()

    try:
        metadata = probe_video(source)
    except FFmpegError as exc:
        raise SplitError(str(exc)) from exc

    logger.info("source: %s", metadata.describe())
    if metadata.is_variable_frame_rate:
        logger.warning(
            "%s looks variable-frame-rate (base %.3f fps, average %.3f fps). "
            "Frame-index arithmetic assumes a constant rate, so annotation "
            "timestamps may not line up with pose rows. Re-encode to constant "
            "frame rate first: ffmpeg -i in.mp4 -vsync cfr -r %.3f out.mp4",
            source.name,
            float(metadata.fps),
            float(metadata.avg_fps),
            float(metadata.fps),
        )
    if not metadata.frame_count_is_exact:
        logger.warning(
            "frame count for %s was derived from its duration rather than read "
            "from the container; a clip cut at the very end of the file may come "
            "up short.",
            source.name,
        )

    segments = discover_segments(source, metadata, config, show_progress=show_progress)
    return cut_segments(source, metadata, segments, output_dir, config)
