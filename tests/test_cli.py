"""End-to-end tests for the command line, exercising real ffmpeg.

These cover the workflow the ingestion stage is actually built around: detect
rough boundaries, export them for hand-correction, then cut from the corrected
sheet. The final test walks that whole loop and checks the clips it produces
contain the exact source frames the sheet asked for.
"""

from __future__ import annotations

import json

import pytest

from smartref.cli import build_parser, main
from smartref.manifest import ClipManifest
from smartref.segments import Segment
from smartref.strategies import write_segments_csv

from .conftest import NTSC, SYNTHETIC_FRAME_COUNT, requires_ffmpeg


class TestParser:
    """Argument parsing needs no ffmpeg."""

    def test_split_requires_an_input(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["split"])

    def test_split_defaults(self):
        args = build_parser().parse_args(["split", "-i", "game.mp4"])
        assert args.strategy == "scene"
        assert args.crf == 18
        assert not args.dry_run

    def test_unknown_strategy_is_rejected(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["split", "-i", "g.mp4", "--strategy", "magic"])

    def test_a_subcommand_is_required(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args([])

    def test_probe_parses(self):
        args = build_parser().parse_args(["probe", "game.mp4"])
        assert args.command == "probe"


def test_timestamps_strategy_without_a_sheet_fails_cleanly(tmp_path, caplog):
    """A missing --segments must be a message, not a traceback."""
    exit_code = main(
        ["split", "-i", str(tmp_path / "any.mp4"), "--strategy", "timestamps"]
    )
    assert exit_code == 1
    assert "requires --segments" in caplog.text


pytestmark_ffmpeg = [pytest.mark.ffmpeg, requires_ffmpeg]


@pytest.mark.ffmpeg
@requires_ffmpeg
class TestProbeCommand:
    def test_reports_the_exact_frame_rate(self, synthetic_video, capsys):
        assert main(["probe", str(synthetic_video)]) == 0
        output = capsys.readouterr().out
        assert "30000/1001" in output
        assert f"{SYNTHETIC_FRAME_COUNT}" in output

    def test_missing_file_is_a_clean_error(self, tmp_path, caplog):
        assert main(["probe", str(tmp_path / "absent.mp4")]) == 1
        assert "no such video" in caplog.text


@pytest.mark.ffmpeg
@requires_ffmpeg
class TestSplitDryRun:
    def test_writes_nothing(self, synthetic_video, tmp_path):
        output_dir = tmp_path / "clips"
        exit_code = main(
            [
                "split",
                "-i",
                str(synthetic_video),
                "-o",
                str(output_dir),
                "--dry-run",
            ]
        )
        assert exit_code == 0
        assert not output_dir.exists()

    def test_exports_segments_for_hand_correction(self, synthetic_video, tmp_path):
        sheet = tmp_path / "segments.csv"
        exit_code = main(
            [
                "split",
                "-i",
                str(synthetic_video),
                "--dry-run",
                "--export-segments",
                str(sheet),
            ]
        )
        assert exit_code == 0
        assert sheet.exists()
        header = sheet.read_text(encoding="utf-8").splitlines()[0]
        assert header.startswith("start,end,start_frame,end_frame")


@pytest.mark.ffmpeg
@requires_ffmpeg
class TestSplitFromTimestamps:
    @pytest.fixture
    def sheet(self, tmp_path):
        """A hand-written segment sheet naming two known frame ranges."""
        return write_segments_csv(
            tmp_path / "segments.csv",
            [
                Segment(5, 20, label="travel", note="clear gather"),
                Segment(30, 50, label="legal"),
            ],
            fps=NTSC,
        )

    def run_split(self, synthetic_video, sheet, output_dir, *extra):
        return main(
            [
                "split",
                "-i",
                str(synthetic_video),
                "-o",
                str(output_dir),
                "--strategy",
                "timestamps",
                "--segments",
                str(sheet),
                *extra,
            ]
        )

    def test_writes_one_clip_per_segment(self, synthetic_video, sheet, tmp_path):
        output_dir = tmp_path / "clips"
        assert self.run_split(synthetic_video, sheet, output_dir) == 0
        assert len(sorted(output_dir.glob("*.mp4"))) == 2

    def test_clip_filenames_are_deterministic_and_sorted_by_time(
        self, synthetic_video, sheet, tmp_path
    ):
        output_dir = tmp_path / "clips"
        self.run_split(synthetic_video, sheet, output_dir)
        names = sorted(p.name for p in output_dir.glob("*.mp4"))
        assert names == [
            "synthetic_000005_000020.mp4",
            "synthetic_000030_000050.mp4",
        ]

    def test_writes_a_manifest_describing_every_clip(
        self, synthetic_video, sheet, tmp_path
    ):
        output_dir = tmp_path / "clips"
        self.run_split(synthetic_video, sheet, output_dir)

        manifest = ClipManifest.load(output_dir / "manifest.json")
        assert len(manifest) == 2
        assert manifest.fps == NTSC
        assert manifest.strategy == "timestamps"
        assert not manifest.inaccurate_clips()

        first = manifest.clips[0]
        assert (first.source_start_frame, first.source_end_frame) == (5, 20)
        assert first.frame_count == 15
        assert first.provisional_label == "travel"
        assert first.note == "clear gather"

    def test_manifest_records_the_source_hash_for_provenance(
        self, synthetic_video, sheet, tmp_path
    ):
        output_dir = tmp_path / "clips"
        self.run_split(synthetic_video, sheet, output_dir)
        manifest = ClipManifest.load(output_dir / "manifest.json")
        assert len(manifest.source_sha256) == 64
        assert all(c.source_sha256 == manifest.source_sha256 for c in manifest.clips)

    def test_manifest_stores_the_frame_rate_as_an_exact_rational(
        self, synthetic_video, sheet, tmp_path
    ):
        output_dir = tmp_path / "clips"
        self.run_split(synthetic_video, sheet, output_dir)
        raw = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        assert raw["fps"] == "30000/1001"

    def test_manifest_records_the_settings_that_produced_it(
        self, synthetic_video, sheet, tmp_path
    ):
        output_dir = tmp_path / "clips"
        self.run_split(synthetic_video, sheet, output_dir, "--crf", "20")
        manifest = ClipManifest.load(output_dir / "manifest.json")
        assert manifest.strategy_params["crf"] == 20

    def test_clips_hold_exactly_the_frames_the_sheet_asked_for(
        self, synthetic_video, sheet, tmp_path, read_clip_frames
    ):
        """The end-to-end guarantee, from CSV row to decoded pixels."""
        output_dir = tmp_path / "clips"
        self.run_split(synthetic_video, sheet, output_dir)

        manifest = ClipManifest.load(output_dir / "manifest.json")
        for clip, path in zip(
            manifest.clips,
            manifest.resolve_clip_paths(output_dir / "manifest.json"),
            strict=True,
        ):
            assert read_clip_frames(path) == list(
                range(clip.source_start_frame, clip.source_end_frame)
            )

    def test_rerunning_reproduces_identical_clip_ids(
        self, synthetic_video, sheet, tmp_path
    ):
        # Determinism is what lets a partly finished annotation pass survive a
        # re-run of ingestion instead of being orphaned.
        first_dir, second_dir = tmp_path / "one", tmp_path / "two"
        self.run_split(synthetic_video, sheet, first_dir)
        self.run_split(synthetic_video, sheet, second_dir)

        first = ClipManifest.load(first_dir / "manifest.json")
        second = ClipManifest.load(second_dir / "manifest.json")
        assert [c.clip_id for c in first] == [c.clip_id for c in second]

    def test_padding_widens_the_clips(self, synthetic_video, sheet, tmp_path):
        output_dir = tmp_path / "clips"
        # 0.1s at 29.97 fps is 3 frames; the segments are 10 frames apart so the
        # padding fits without the neighbours colliding.
        self.run_split(
            synthetic_video, sheet, output_dir, "--pad-pre", "0.1", "--pad-post", "0.1"
        )
        manifest = ClipManifest.load(output_dir / "manifest.json")
        assert manifest.clips[0].source_start_frame == 2
        assert manifest.clips[0].source_end_frame == 23

    def test_duration_filter_drops_short_clips(self, synthetic_video, sheet, tmp_path):
        output_dir = tmp_path / "clips"
        # The first segment is 15 frames (~0.5s), the second 20 (~0.67s).
        self.run_split(synthetic_video, sheet, output_dir, "--min-clip-seconds", "0.6")
        manifest = ClipManifest.load(output_dir / "manifest.json")
        assert len(manifest) == 1
        assert manifest.clips[0].source_start_frame == 30

    def test_filtering_everything_out_is_a_clean_error(
        self, synthetic_video, sheet, tmp_path, caplog
    ):
        exit_code = self.run_split(
            synthetic_video, sheet, tmp_path / "clips", "--min-clip-seconds", "60"
        )
        assert exit_code == 1
        assert "no segments survived" in caplog.text


@pytest.mark.ffmpeg
@requires_ffmpeg
def test_detect_export_correct_cut_round_trip(
    synthetic_video, tmp_path, read_clip_frames
):
    """The intended workflow, start to finish.

    Detect boundaries, export them, edit the sheet the way a labeller would, then
    cut from it -- and confirm the clip holds the frames the edit asked for.
    """
    sheet = tmp_path / "segments.csv"
    assert (
        main(
            [
                "split",
                "-i",
                str(synthetic_video),
                "--dry-run",
                "--export-segments",
                str(sheet),
            ]
        )
        == 0
    )

    # Stand in for the human pass: replace the detector's guesses with one
    # hand-chosen range, written as a timecode the way someone reading a video
    # player would type it.
    sheet.write_text(
        "start,end,start_frame,end_frame,duration_s,label,note\n"
        "00:00:00.400,00:00:01.000,,,,travel,hand-marked\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "clips"
    assert (
        main(
            [
                "split",
                "-i",
                str(synthetic_video),
                "-o",
                str(output_dir),
                "--strategy",
                "timestamps",
                "--segments",
                str(sheet),
            ]
        )
        == 0
    )

    manifest = ClipManifest.load(output_dir / "manifest.json")
    assert len(manifest) == 1
    clip = manifest.clips[0]
    # 0.4s and 1.0s at 30000/1001 fps floor to frames 11 and 29.
    assert (clip.source_start_frame, clip.source_end_frame) == (11, 29)
    assert clip.provisional_label == "travel"

    path = manifest.resolve_clip_paths(output_dir / "manifest.json")[0]
    assert read_clip_frames(path) == list(range(11, 29))
