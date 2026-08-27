"""Tests for the clip manifest.

The manifest is the contract every later stage reads, so the properties worth
protecting are: it round-trips without losing precision, clip IDs are stable
across runs, and a schema it cannot understand is refused rather than
half-parsed.
"""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from smartref.manifest import (
    SCHEMA_VERSION,
    ClipManifest,
    ClipRecord,
    ManifestError,
    make_clip_id,
)

NTSC = Fraction(30000, 1001)


def make_record(**overrides) -> ClipRecord:
    """Build a valid ClipRecord, overriding only the fields a test cares about."""
    defaults = dict(
        clip_id="game_000100_000250",
        path="game_000100_000250.mp4",
        source_video="data/raw/game.mp4",
        source_sha256="a" * 64,
        source_start_frame=100,
        source_end_frame=250,
        frame_count=150,
        fps=NTSC,
        width=1920,
        height=1080,
        strategy="scene",
    )
    defaults.update(overrides)
    return ClipRecord(**defaults)


class TestMakeClipId:
    def test_is_deterministic(self):
        assert make_clip_id("game", 100, 250) == make_clip_id("game", 100, 250)

    def test_encodes_the_frame_range(self):
        assert make_clip_id("game", 100, 250) == "game_000100_000250"

    def test_zero_padding_keeps_lexical_order_equal_to_time_order(self):
        ids = [make_clip_id("game", start, start + 50) for start in (5, 100, 20000)]
        assert ids == sorted(ids)

    def test_sanitises_characters_that_are_awkward_in_filenames(self):
        clip_id = make_clip_id("my game (1080p) [final]", 0, 10)
        assert set(clip_id) <= set(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        )

    def test_falls_back_when_the_stem_sanitises_to_nothing(self):
        assert make_clip_id("!!!", 0, 10).startswith("source_")


class TestClipRecord:
    def test_round_trips_through_a_dict(self):
        record = make_record()
        assert ClipRecord.from_dict(record.to_dict()) == record

    def test_frame_rate_is_stored_as_an_exact_rational(self):
        # 29.97 as a float would lose the exactness every frame index depends on.
        assert make_record().to_dict()["fps"] == "30000/1001"

    def test_frame_rate_survives_the_round_trip_exactly(self):
        assert ClipRecord.from_dict(make_record().to_dict()).fps == NTSC

    def test_detects_a_clip_that_is_not_frame_accurate(self):
        assert make_record().is_frame_accurate
        assert not make_record(frame_count=149).is_frame_accurate

    def test_duration_uses_the_exact_rate(self):
        record = make_record(frame_count=30000, source_end_frame=30100)
        assert record.duration_seconds == pytest.approx(1001.0)

    def test_reports_where_the_clip_starts_in_the_source(self):
        assert make_record().source_start_timecode == "00:00:03.337"

    def test_rejects_a_record_missing_a_required_field(self):
        broken = make_record().to_dict()
        del broken["source_sha256"]
        with pytest.raises(ManifestError, match="source_sha256"):
            ClipRecord.from_dict(broken)


class TestClipManifest:
    def test_round_trips_through_a_dict(self):
        manifest = ClipManifest(
            source_video="data/raw/game.mp4",
            source_sha256="b" * 64,
            fps=NTSC,
            source_frame_count=10000,
            clips=[make_record()],
            strategy="scene",
            strategy_params={"threshold": 27.0},
        )
        restored = ClipManifest.from_dict(manifest.to_dict())
        assert restored.clips == manifest.clips
        assert restored.fps == NTSC
        assert restored.strategy_params == {"threshold": 27.0}

    def test_round_trips_through_a_file(self, tmp_path):
        manifest = ClipManifest(
            source_video="game.mp4",
            source_sha256="c" * 64,
            fps=NTSC,
            source_frame_count=10000,
            clips=[make_record()],
        )
        path = manifest.save(tmp_path / "nested" / "manifest.json")
        assert path.exists()
        assert ClipManifest.load(path).clips == manifest.clips

    def test_save_leaves_no_temporary_file_behind(self, tmp_path):
        manifest = ClipManifest(
            source_video="game.mp4",
            source_sha256="d" * 64,
            fps=NTSC,
            source_frame_count=100,
        )
        manifest.save(tmp_path / "manifest.json")
        assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]

    def test_save_is_atomic_over_an_existing_manifest(self, tmp_path):
        # A half-written manifest that shadows a good one would silently orphan a
        # set of labels, so the write goes through a rename.
        path = tmp_path / "manifest.json"
        first = ClipManifest(
            source_video="a.mp4", source_sha256="e" * 64, fps=NTSC, source_frame_count=100
        )
        first.save(path)
        second = ClipManifest(
            source_video="b.mp4", source_sha256="f" * 64, fps=NTSC, source_frame_count=200
        )
        second.save(path)
        assert ClipManifest.load(path).source_video == "b.mp4"

    def test_written_json_is_human_readable(self, tmp_path):
        path = ClipManifest(
            source_video="game.mp4",
            source_sha256="0" * 64,
            fps=NTSC,
            source_frame_count=100,
        ).save(tmp_path / "manifest.json")
        text = path.read_text(encoding="utf-8")
        assert text.endswith("\n")
        assert "\n  " in text  # indented, so it diffs cleanly in review

    def test_refuses_a_newer_schema_version(self):
        payload = ClipManifest(
            source_video="game.mp4",
            source_sha256="1" * 64,
            fps=NTSC,
            source_frame_count=100,
        ).to_dict()
        payload["schema_version"] = SCHEMA_VERSION + 1
        with pytest.raises(ManifestError, match="newer"):
            ClipManifest.from_dict(payload)

    def test_reports_a_missing_file_clearly(self, tmp_path):
        with pytest.raises(ManifestError, match="no manifest"):
            ClipManifest.load(tmp_path / "absent.json")

    def test_reports_invalid_json_clearly(self, tmp_path):
        path = tmp_path / "manifest.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ManifestError, match="valid JSON"):
            ClipManifest.load(path)

    def test_rejects_json_that_is_not_an_object(self, tmp_path):
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        with pytest.raises(ManifestError, match="JSON object"):
            ClipManifest.load(path)

    def test_coverage_fraction(self):
        manifest = ClipManifest(
            source_video="game.mp4",
            source_sha256="2" * 64,
            fps=NTSC,
            source_frame_count=1000,
            clips=[make_record(frame_count=150), make_record(frame_count=100)],
        )
        assert manifest.coverage_fraction == pytest.approx(0.25)

    def test_coverage_fraction_is_zero_for_an_empty_source(self):
        manifest = ClipManifest(
            source_video="game.mp4",
            source_sha256="3" * 64,
            fps=NTSC,
            source_frame_count=0,
        )
        assert manifest.coverage_fraction == 0.0

    def test_surfaces_clips_that_are_not_frame_accurate(self):
        manifest = ClipManifest(
            source_video="game.mp4",
            source_sha256="4" * 64,
            fps=NTSC,
            source_frame_count=1000,
            clips=[make_record(), make_record(frame_count=149)],
        )
        assert len(manifest.inaccurate_clips()) == 1
        assert any("WARNING" in line for line in manifest.summary_lines())

    def test_resolves_clip_paths_relative_to_the_manifest(self, tmp_path):
        manifest = ClipManifest(
            source_video="game.mp4",
            source_sha256="5" * 64,
            fps=NTSC,
            source_frame_count=1000,
            clips=[make_record()],
        )
        path = manifest.save(tmp_path / "clips" / "manifest.json")
        resolved = manifest.resolve_clip_paths(path)
        assert resolved[0] == tmp_path / "clips" / "game_000100_000250.mp4"

    def test_supports_len_and_iteration(self):
        manifest = ClipManifest(
            source_video="game.mp4",
            source_sha256="6" * 64,
            fps=NTSC,
            source_frame_count=1000,
            clips=[make_record(), make_record()],
        )
        assert len(manifest) == 2
        assert len(list(manifest)) == 2

    def test_stamps_a_creation_time_automatically(self):
        manifest = ClipManifest(
            source_video="game.mp4",
            source_sha256="7" * 64,
            fps=NTSC,
            source_frame_count=100,
        )
        assert manifest.created_at
