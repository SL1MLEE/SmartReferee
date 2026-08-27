"""The clip manifest: ingestion's output contract.

Everything downstream reads this file rather than scanning a directory. The pose
extractor iterates it to know what to process, the annotation tool keys rows to
``clip_id``, and evaluation groups clips by ``source_sha256`` so that two clips
cut from the same source video cannot land on opposite sides of a train/test
split. Directory scanning would give none of that, and would silently pick up
stray files a previous run left behind.

Design notes:

Frame rate is stored as an exact rational string
    ``"30000/1001"``, never ``29.97``. A labeller's timestamp becomes a frame
    index by way of this number, so it has to be the real one -- see
    :mod:`smartref.timing`.

Clip IDs are deterministic
    ``{source_stem}_{start_frame:06d}_{end_frame:06d}``. Re-running the splitter
    on the same input with the same settings reproduces the same IDs, so a
    partially finished annotation pass survives a re-run instead of being
    orphaned. The zero padding keeps lexical and chronological order the same,
    which is what you want when eyeballing a directory listing.

The source hash is recorded
    ``source_sha256`` pins which byte-exact file a clip came from, so a
    re-encoded or re-downloaded source cannot quietly invalidate a set of labels.

Clip paths are stored relative to the manifest
    So the clip directory stays movable between the workstation, a container and
    a colleague's machine without rewriting the manifest. The *source* path is
    recorded as it was given, since the source usually lives outside the clip
    directory and is identified by its hash anyway.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from .timing import format_timecode, parse_frame_rate

__all__ = [
    "SCHEMA_VERSION",
    "ClipRecord",
    "ClipManifest",
    "make_clip_id",
    "ManifestError",
]

#: Bumped on any breaking change to the on-disk shape. Readers refuse a manifest
#: from a newer major version rather than guessing at unknown fields.
SCHEMA_VERSION = 1


class ManifestError(RuntimeError):
    """Raised when a manifest cannot be read, or is internally inconsistent."""


def make_clip_id(source_stem: str, start_frame: int, end_frame: int) -> str:
    """Build the deterministic clip identifier for a frame range.

    Also used as the clip's filename stem, so it is restricted to characters that
    are safe on every filesystem and need no shell quoting.
    """
    safe_stem = "".join(
        char if (char.isalnum() or char in "-_") else "_" for char in source_stem
    ).strip("_")
    if not safe_stem:
        safe_stem = "source"
    return f"{safe_stem}_{start_frame:06d}_{end_frame:06d}"


@dataclass
class ClipRecord:
    """One extracted clip, and everything needed to trace it back to its source.

    Attributes:
        clip_id: Deterministic identifier; also the filename stem.
        path: Clip location, relative to the manifest file's directory.
        source_video: Source path, relative to the manifest where possible.
        source_sha256: SHA-256 of the source file's bytes.
        source_start_frame: Index of the clip's first frame in the source.
        source_end_frame: Index of the first source frame *after* the clip.
        frame_count: Frames actually written, verified by probing the output.
            Equal to ``source_end_frame - source_start_frame`` on a clean cut; a
            mismatch means the cut was not frame-accurate and is reported rather
            than tolerated.
        fps: Exact frame rate, shared with the source.
        width: Frame width in pixels.
        height: Frame height in pixels.
        strategy: How the segment was found -- ``"scene"`` or ``"timestamps"``.
        provisional_label: Optional label carried in from a timestamp sheet. Not
            authoritative; the annotation stage owns the real label.
        note: Optional free-text note from the timestamp sheet.
    """

    clip_id: str
    path: str
    source_video: str
    source_sha256: str
    source_start_frame: int
    source_end_frame: int
    frame_count: int
    fps: Fraction
    width: int
    height: int
    strategy: str
    provisional_label: str | None = None
    note: str | None = None

    @property
    def duration_seconds(self) -> float:
        """Clip duration in seconds."""
        return float(Fraction(self.frame_count) / self.fps)

    @property
    def source_start_timecode(self) -> str:
        """Where the clip begins in the source, as ``HH:MM:SS.mmm``."""
        return format_timecode(Fraction(self.source_start_frame) / self.fps)

    @property
    def is_frame_accurate(self) -> bool:
        """Whether the clip has exactly the frames that were requested."""
        return self.frame_count == self.source_end_frame - self.source_start_frame

    def to_dict(self) -> dict[str, Any]:
        """Serialise to plain JSON types."""
        return {
            "clip_id": self.clip_id,
            "path": self.path,
            "source_video": self.source_video,
            "source_sha256": self.source_sha256,
            "source_start_frame": self.source_start_frame,
            "source_end_frame": self.source_end_frame,
            "frame_count": self.frame_count,
            # Exact rational, not a float. See the module docstring.
            "fps": f"{self.fps.numerator}/{self.fps.denominator}",
            "width": self.width,
            "height": self.height,
            "strategy": self.strategy,
            "provisional_label": self.provisional_label,
            "note": self.note,
            # Derived, written for human readability only; readers recompute.
            "source_start_timecode": self.source_start_timecode,
            "duration_seconds": round(self.duration_seconds, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClipRecord:
        """Rebuild a record, ignoring the derived display-only fields."""
        try:
            return cls(
                clip_id=data["clip_id"],
                path=data["path"],
                source_video=data["source_video"],
                source_sha256=data["source_sha256"],
                source_start_frame=int(data["source_start_frame"]),
                source_end_frame=int(data["source_end_frame"]),
                frame_count=int(data["frame_count"]),
                fps=parse_frame_rate(data["fps"]),
                width=int(data["width"]),
                height=int(data["height"]),
                strategy=data["strategy"],
                provisional_label=data.get("provisional_label"),
                note=data.get("note"),
            )
        except KeyError as exc:
            raise ManifestError(f"clip record is missing required field {exc}") from exc


@dataclass
class ClipManifest:
    """A set of clips cut from one source video, plus the run's provenance.

    Attributes:
        source_video: Source path as given to the splitter.
        source_sha256: SHA-256 of the source file.
        fps: Exact source frame rate.
        source_frame_count: Total frames in the source.
        clips: The extracted clips, in source order.
        strategy: Segment-discovery strategy used for the run.
        strategy_params: The strategy's settings -- detector threshold, padding,
            duration filters. Recorded so a clip set can be reproduced, and so a
            later "why did this play get split in two" question is answerable.
        created_at: UTC ISO-8601 timestamp of the run.
        schema_version: On-disk schema version.
    """

    source_video: str
    source_sha256: str
    fps: Fraction
    source_frame_count: int
    clips: list[ClipRecord] = field(default_factory=list)
    strategy: str = "unknown"
    strategy_params: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def __iter__(self) -> Iterator[ClipRecord]:
        return iter(self.clips)

    def __len__(self) -> int:
        return len(self.clips)

    @property
    def total_clip_frames(self) -> int:
        """Frames across all clips."""
        return sum(clip.frame_count for clip in self.clips)

    @property
    def coverage_fraction(self) -> float:
        """Share of the source retained as clips, in ``[0, 1]``.

        A very low value after shot detection usually means the duration filter is
        too aggressive; a value near 1 means nothing is being filtered and the
        clips are probably shot boundaries rather than plays.
        """
        if self.source_frame_count <= 0:
            return 0.0
        return self.total_clip_frames / self.source_frame_count

    def inaccurate_clips(self) -> list[ClipRecord]:
        """Clips whose written frame count differs from what was requested."""
        return [clip for clip in self.clips if not clip.is_frame_accurate]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to plain JSON types."""
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "source_video": self.source_video,
            "source_sha256": self.source_sha256,
            "fps": f"{self.fps.numerator}/{self.fps.denominator}",
            "source_frame_count": self.source_frame_count,
            "strategy": self.strategy,
            "strategy_params": self.strategy_params,
            "clip_count": len(self.clips),
            "clips": [clip.to_dict() for clip in self.clips],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClipManifest:
        """Rebuild a manifest, rejecting schema versions this code cannot read."""
        version = int(data.get("schema_version", 0))
        if version > SCHEMA_VERSION:
            raise ManifestError(
                f"manifest schema version {version} is newer than this build "
                f"supports ({SCHEMA_VERSION}); upgrade smartreferee"
            )
        try:
            return cls(
                source_video=data["source_video"],
                source_sha256=data["source_sha256"],
                fps=parse_frame_rate(data["fps"]),
                source_frame_count=int(data["source_frame_count"]),
                clips=[ClipRecord.from_dict(c) for c in data.get("clips", [])],
                strategy=data.get("strategy", "unknown"),
                strategy_params=data.get("strategy_params", {}),
                created_at=data.get("created_at", ""),
                schema_version=version,
            )
        except KeyError as exc:
            raise ManifestError(f"manifest is missing required field {exc}") from exc

    def save(self, path: Path | str) -> Path:
        """Write the manifest as pretty-printed JSON, creating parent directories.

        The write goes to a temporary file in the destination directory and is
        then atomically renamed, so an interrupted run cannot leave a truncated
        manifest that shadows a good one.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + ".tmp")
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        temp_path.write_text(payload + "\n", encoding="utf-8")
        temp_path.replace(path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> ClipManifest:
        """Read a manifest from disk.

        Raises:
            ManifestError: if the file is absent, is not valid JSON, or does not
                match the expected shape.
        """
        path = Path(path)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise ManifestError(f"no manifest at {path}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"manifest at {path} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ManifestError(f"manifest at {path} must contain a JSON object")
        return cls.from_dict(data)

    def resolve_clip_paths(self, manifest_path: Path | str) -> list[Path]:
        """Resolve each clip's stored relative path against the manifest location."""
        base = Path(manifest_path).parent
        return [(base / clip.path).resolve() for clip in self.clips]

    def summary_lines(self) -> Sequence[str]:
        """Short human-readable summary, printed at the end of a split run."""
        lines = [
            f"source        : {self.source_video}",
            f"clips written : {len(self.clips)}",
            f"coverage      : {self.coverage_fraction:.1%} of source frames",
            f"strategy      : {self.strategy}",
        ]
        inaccurate = self.inaccurate_clips()
        if inaccurate:
            lines.append(
                f"WARNING       : {len(inaccurate)} clip(s) have a frame count that "
                f"differs from the requested range"
            )
        return lines
