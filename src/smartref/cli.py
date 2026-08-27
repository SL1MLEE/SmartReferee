"""Command-line entry point for the SmartReferee pipeline.

Subcommands are added here as later stages land; today there are two:

``smartref probe``
    Report a video's real parameters. Worth running on anything new before it
    enters the pipeline, especially self-filmed footage, which is often variable
    frame rate.

``smartref split``
    Cut a source video into clips and write a manifest.

Durations are accepted in seconds at this boundary and converted to frames
immediately, because seconds are what a person reads off a video player while
frames are what the pipeline is defined in.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from .segments import Segment
from .splitter import SplitConfig, SplitError, cut_segments, discover_segments
from .strategies import write_segments_csv
from .timing import format_timecode
from .video import FFmpegError, VideoMetadata, probe_video, require_ffmpeg, sha256_file

__all__ = ["main", "build_parser"]

logger = logging.getLogger("smartref")

DEFAULT_OUTPUT_DIR = Path("data/clips")
MANIFEST_FILENAME = "manifest.json"


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for all subcommands."""
    parser = argparse.ArgumentParser(
        prog="smartref",
        description="Traveling-violation detection pipeline for basketball footage.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show debug-level logging"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="only show warnings and errors"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_probe_parser(subparsers)
    _add_split_parser(subparsers)
    return parser


def _add_probe_parser(subparsers) -> None:
    probe = subparsers.add_parser(
        "probe",
        help="report a video's frame rate, size and frame count",
        description=(
            "Print a video's real parameters. Run this on new footage before "
            "labelling it: a variable-frame-rate source breaks the assumption "
            "that a timestamp maps to a frame index by multiplication."
        ),
    )
    probe.add_argument("input", type=Path, help="video file to inspect")
    probe.add_argument(
        "--exact-frames",
        action="store_true",
        help=(
            "decode the whole file to count frames exactly, instead of trusting "
            "container metadata (slow, but authoritative)"
        ),
    )


def _add_split_parser(subparsers) -> None:
    split = subparsers.add_parser(
        "split",
        help="cut a source video into clips",
        description=(
            "Cut a source video into play-level clips and write a manifest. "
            "Clips are re-encoded rather than stream-copied so that frame 0 of a "
            "clip is exactly the frame requested; annotation frame indices depend "
            "on this."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Typical workflow:\n"
            "  1. smartref split -i game.mp4 --dry-run \\\n"
            "       --export-segments segments.csv\n"
            "  2. edit segments.csv: fix boundaries, delete cutaways, mark labels\n"
            "  3. smartref split -i game.mp4 --strategy timestamps \\\n"
            "       --segments segments.csv\n"
        ),
    )
    split.add_argument(
        "-i", "--input", type=Path, required=True, help="source video to split"
    )
    split.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for clips and manifest (default: {DEFAULT_OUTPUT_DIR})",
    )
    split.add_argument(
        "--strategy",
        choices=("scene", "timestamps"),
        default="scene",
        help=(
            "how to find segments: 'scene' detects shot boundaries, 'timestamps' "
            "reads a CSV. Shot boundaries are not play boundaries -- use 'scene' "
            "to bootstrap a CSV, then 'timestamps' to cut. (default: scene)"
        ),
    )

    detection = split.add_argument_group("shot detection (--strategy scene)")
    detection.add_argument(
        "--threshold",
        type=float,
        default=27.0,
        help="content-detector sensitivity; lower cuts more eagerly (default: 27.0)",
    )
    detection.add_argument(
        "--min-scene-seconds",
        type=float,
        default=0.5,
        help="shortest shot the detector will emit (default: 0.5)",
    )
    detection.add_argument(
        "--adaptive",
        action="store_true",
        help=(
            "use the adaptive detector, which is more robust to arena lighting "
            "and camera pans than a fixed threshold"
        ),
    )

    sheet = split.add_argument_group("timestamp sheet (--strategy timestamps)")
    sheet.add_argument(
        "--segments",
        type=Path,
        help="CSV of segments to cut; required for --strategy timestamps",
    )

    shaping = split.add_argument_group("clip shaping")
    shaping.add_argument(
        "--pad-pre",
        type=float,
        default=0.0,
        help=(
            "seconds of handle before each segment. Broadcast cuts land after the "
            "play resolves, so a handle here recovers the gather. (default: 0.0)"
        ),
    )
    shaping.add_argument(
        "--pad-post",
        type=float,
        default=0.0,
        help="seconds of handle after each segment (default: 0.0)",
    )
    shaping.add_argument(
        "--min-clip-seconds",
        type=float,
        help="drop clips shorter than this; filters out graphics and cutaways",
    )
    shaping.add_argument(
        "--max-clip-seconds",
        type=float,
        help="drop clips longer than this; catches missed cuts",
    )

    encoding = split.add_argument_group("encoding")
    encoding.add_argument(
        "--crf",
        type=int,
        default=18,
        help=(
            "x264 quality, 0-51, lower is better. The default of 18 is "
            "near-lossless; generation loss hurts pose estimation most on the "
            "small fast details that matter here. (default: 18)"
        ),
    )
    encoding.add_argument(
        "--preset", default="veryfast", help="x264 speed preset (default: veryfast)"
    )
    encoding.add_argument(
        "--no-audio",
        action="store_true",
        help=(
            "drop the audio track. Audio is kept by default because a referee's "
            "whistle is a useful cue when labelling."
        ),
    )
    encoding.add_argument(
        "--no-verify",
        action="store_true",
        help=(
            "skip the post-cut frame count check. Not recommended: the check is "
            "what catches a cut that silently shifted."
        ),
    )

    output = split.add_argument_group("output control")
    output.add_argument(
        "--dry-run",
        action="store_true",
        help="find and report segments without cutting anything",
    )
    output.add_argument(
        "--export-segments",
        type=Path,
        help="write the discovered segments to a CSV for hand-correction",
    )
    output.add_argument(
        "--manifest",
        type=Path,
        help=f"manifest path (default: <output-dir>/{MANIFEST_FILENAME})",
    )
    output.add_argument(
        "--fail-fast",
        action="store_true",
        help="abort on the first clip that fails to cut, instead of continuing",
    )


def _configure_logging(*, verbose: bool, quiet: bool) -> None:
    """Set up console logging at the level the flags ask for."""
    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stderr)


def _seconds_to_frames(seconds: float, fps: Fraction) -> int:
    """Convert a duration in seconds to a frame count, rounding to nearest."""
    return int(Fraction(str(seconds)) * fps + Fraction(1, 2))


def cmd_probe(args: argparse.Namespace) -> int:
    """Print a video's parameters."""
    require_ffmpeg()
    metadata = probe_video(args.input, exact_frame_count=args.exact_frames)

    print(f"path          : {metadata.path}")
    print(f"resolution    : {metadata.width}x{metadata.height}")
    print(
        f"frame rate    : {float(metadata.fps):.5f} fps "
        f"(exactly {metadata.fps.numerator}/{metadata.fps.denominator})"
    )
    print(f"average rate  : {float(metadata.avg_fps):.5f} fps")
    source = "counted" if metadata.frame_count_is_exact else "from metadata"
    print(f"frames        : {metadata.frame_count} ({source})")
    print(f"duration      : {metadata.duration_seconds:.3f}s")
    print(f"codec         : {metadata.codec}")

    if metadata.is_variable_frame_rate:
        print()
        print(
            "WARNING: base and average frame rates disagree, which suggests a\n"
            "variable frame rate. Frame-index arithmetic assumes a constant rate,\n"
            "so labelled timestamps may not line up with extracted pose rows.\n"
            "Re-encode to constant frame rate before labelling:\n"
            f"  ffmpeg -i {metadata.path} -vsync cfr -r {float(metadata.fps):.3f} out.mp4"
        )
    return 0


def _print_segment_table(segments: Sequence[Segment], metadata: VideoMetadata) -> None:
    """Print discovered segments as an aligned table."""
    print()
    print(f"{'#':>4}  {'start':>12}  {'end':>12}  {'frames':>12}  {'dur':>7}  label")
    print("-" * 76)
    for index, segment in enumerate(segments, start=1):
        duration = float(segment.duration_seconds(metadata.fps))
        frame_range = f"{segment.start_frame}-{segment.end_frame}"
        print(
            f"{index:>4}  "
            f"{format_timecode(segment.start_seconds(metadata.fps)):>12}  "
            f"{format_timecode(segment.end_seconds(metadata.fps)):>12}  "
            f"{frame_range:>12}  "
            f"{duration:>6.2f}s  "
            f"{segment.label or ''}"
        )
    print("-" * 76)
    total = sum(segment.frame_count for segment in segments)
    print(
        f"{len(segments)} segment(s), "
        f"{total} frames, "
        f"{float(Fraction(total) / metadata.fps):.1f}s total"
    )


def cmd_split(args: argparse.Namespace) -> int:
    """Discover segments and cut them into clips."""
    require_ffmpeg()

    if args.strategy == "timestamps" and args.segments is None:
        raise SplitError("--strategy timestamps requires --segments PATH")

    metadata = probe_video(args.input)
    logger.info("source: %s", metadata.describe())
    if metadata.is_variable_frame_rate:
        logger.warning(
            "%s looks variable-frame-rate (base %.3f, average %.3f fps); "
            "run 'smartref probe' for details before labelling it.",
            args.input.name,
            float(metadata.fps),
            float(metadata.avg_fps),
        )

    fps = metadata.fps
    config = SplitConfig(
        strategy=args.strategy,
        threshold=args.threshold,
        min_scene_len_frames=max(1, _seconds_to_frames(args.min_scene_seconds, fps)),
        adaptive=args.adaptive,
        segments_csv=args.segments,
        pad_pre_frames=_seconds_to_frames(args.pad_pre, fps),
        pad_post_frames=_seconds_to_frames(args.pad_post, fps),
        min_clip_frames=(
            _seconds_to_frames(args.min_clip_seconds, fps)
            if args.min_clip_seconds is not None
            else None
        ),
        max_clip_frames=(
            _seconds_to_frames(args.max_clip_seconds, fps)
            if args.max_clip_seconds is not None
            else None
        ),
        crf=args.crf,
        preset=args.preset,
        keep_audio=not args.no_audio,
        verify=not args.no_verify,
        continue_on_error=not args.fail_fast,
    )

    segments = discover_segments(
        args.input, metadata, config, show_progress=not args.quiet
    )

    if args.export_segments:
        write_segments_csv(args.export_segments, segments, fps=fps)
        print(f"wrote {len(segments)} segment(s) to {args.export_segments}")

    if args.dry_run:
        _print_segment_table(segments, metadata)
        print()
        print("dry run: nothing was cut.")
        if not args.export_segments:
            print(
                "Re-run with --export-segments segments.csv to hand-correct these "
                "boundaries, then cut with --strategy timestamps."
            )
        return 0

    logger.info("hashing %s for provenance", args.input.name)
    source_hash = sha256_file(args.input)

    report = cut_segments(
        args.input,
        metadata,
        segments,
        args.output_dir,
        config,
        source_sha256=source_hash,
    )

    manifest_path = args.manifest or (args.output_dir / MANIFEST_FILENAME)
    report.manifest.save(manifest_path)

    print()
    for line in report.manifest.summary_lines():
        print(line)
    print(f"manifest      : {manifest_path}")

    if report.failures:
        print()
        print(f"{len(report.failures)} clip(s) failed to cut:")
        for segment, reason in report.failures:
            print(f"  frames {segment.start_frame}-{segment.end_frame}: {reason}")

    return 0 if report.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch, converting expected failures into exit codes.

    Returns:
        0 on success, 1 on a handled error or a partially failed run.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose, quiet=args.quiet)

    handlers = {"probe": cmd_probe, "split": cmd_split}
    try:
        return handlers[args.command](args)
    except (SplitError, FFmpegError) as exc:
        # Expected, actionable failures: report the message, not a traceback.
        logger.error("error: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.error("interrupted")
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
