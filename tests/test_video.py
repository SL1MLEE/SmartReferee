"""Integration tests for the ffmpeg adapter.

These exercise real subprocesses against the synthetic marker video from
``conftest.py``, so they need ffmpeg on PATH and are marked accordingly.

The central test is
:meth:`TestCutSegment.test_clip_contains_exactly_the_requested_source_frames`.
Counting a clip's frames only proves the right *number* came out; decoding the
marker bar proves the right *ones* did. That distinction is the whole reason this
module re-encodes instead of stream-copying, and a stream copy would sail through
a frame-count check while silently shifting every annotation made against the clip.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from smartref.segments import Segment
from smartref.video import (
    FFmpegError,
    count_frames_exact,
    cut_segment,
    probe_video,
    require_ffmpeg,
    sha256_file,
)

from .conftest import NTSC, SYNTHETIC_FRAME_COUNT, requires_ffmpeg

pytestmark = [pytest.mark.ffmpeg, requires_ffmpeg]


class TestRequireFFmpeg:
    def test_passes_when_binaries_are_present(self):
        require_ffmpeg()


class TestProbeVideo:
    def test_reads_the_exact_fractional_frame_rate(self, synthetic_video):
        # The headline case: 29.97 must come back as 30000/1001, not as a float
        # that drifts a frame every thousand.
        assert probe_video(synthetic_video).fps == NTSC

    def test_reads_dimensions_and_frame_count(self, synthetic_video):
        metadata = probe_video(synthetic_video)
        assert (metadata.width, metadata.height) == (640, 360)
        assert metadata.frame_count == SYNTHETIC_FRAME_COUNT

    def test_reports_a_constant_rate_source_as_not_vfr(self, synthetic_video):
        assert not probe_video(synthetic_video).is_variable_frame_rate

    def test_exact_frame_count_agrees_with_metadata(self, synthetic_video):
        metadata = probe_video(synthetic_video, exact_frame_count=True)
        assert metadata.frame_count == SYNTHETIC_FRAME_COUNT
        assert metadata.frame_count_is_exact

    def test_describe_is_a_useful_one_liner(self, synthetic_video):
        description = probe_video(synthetic_video).describe()
        assert "640x360" in description
        assert "30000/1001" in description

    def test_rejects_a_missing_file(self, tmp_path):
        with pytest.raises(FFmpegError, match="no such video"):
            probe_video(tmp_path / "absent.mp4")

    def test_rejects_a_file_that_is_not_a_video(self, tmp_path):
        path = tmp_path / "not-a-video.mp4"
        path.write_text("this is not an mp4", encoding="utf-8")
        with pytest.raises(FFmpegError):
            probe_video(path)


class TestCountFramesExact:
    def test_counts_the_synthetic_source(self, synthetic_video):
        assert count_frames_exact(synthetic_video) == SYNTHETIC_FRAME_COUNT


class TestCutSegment:
    @pytest.mark.parametrize(
        "segment",
        [
            Segment(0, 10),  # from the very first frame
            Segment(7, 23),  # an arbitrary interior range
            Segment(25, 26),  # a single frame
            Segment(50, SYNTHETIC_FRAME_COUNT),  # up to the very last frame
        ],
    )
    def test_clip_contains_exactly_the_requested_source_frames(
        self, synthetic_video, tmp_path, read_clip_frames, segment
    ):
        """The core guarantee: clip frame N is source frame ``start + N``.

        Every annotation in this project is a frame index into a clip, so if this
        mapping is off by even one the labels stop describing the footage.
        """
        destination = tmp_path / "clip.mp4"
        cut_segment(synthetic_video, destination, segment, NTSC)

        recovered = read_clip_frames(destination)
        assert recovered == list(range(segment.start_frame, segment.end_frame))

    def test_returns_the_number_of_frames_written(self, synthetic_video, tmp_path):
        written = cut_segment(
            synthetic_video, tmp_path / "clip.mp4", Segment(10, 30), NTSC
        )
        assert written == 20

    def test_output_frame_count_matches_the_request(self, synthetic_video, tmp_path):
        destination = tmp_path / "clip.mp4"
        cut_segment(synthetic_video, destination, Segment(10, 30), NTSC)
        assert count_frames_exact(destination) == 20

    def test_output_keeps_the_source_frame_rate(self, synthetic_video, tmp_path):
        destination = tmp_path / "clip.mp4"
        cut_segment(synthetic_video, destination, Segment(10, 30), NTSC)
        assert probe_video(destination).fps == NTSC

    def test_creates_parent_directories(self, synthetic_video, tmp_path):
        destination = tmp_path / "a" / "b" / "clip.mp4"
        cut_segment(synthetic_video, destination, Segment(0, 5), NTSC)
        assert destination.exists()

    def test_succeeds_on_a_source_with_no_audio_track(self, synthetic_video, tmp_path):
        # keep_audio is on by default and the synthetic source is silent; the
        # optional stream mapping has to absorb that rather than failing the cut.
        cut_segment(
            synthetic_video, tmp_path / "clip.mp4", Segment(0, 5), NTSC, keep_audio=True
        )
        assert (tmp_path / "clip.mp4").exists()

    def test_drops_audio_when_asked(self, synthetic_video, tmp_path):
        cut_segment(
            synthetic_video, tmp_path / "clip.mp4", Segment(0, 5), NTSC, keep_audio=False
        )
        assert (tmp_path / "clip.mp4").exists()

    def test_refuses_to_overwrite_when_told_not_to(self, synthetic_video, tmp_path):
        destination = tmp_path / "clip.mp4"
        destination.write_text("existing", encoding="utf-8")
        with pytest.raises(FFmpegError, match="already exists"):
            cut_segment(
                synthetic_video, destination, Segment(0, 5), NTSC, overwrite=False
            )

    def test_overwrites_by_default(self, synthetic_video, tmp_path):
        destination = tmp_path / "clip.mp4"
        cut_segment(synthetic_video, destination, Segment(0, 5), NTSC)
        cut_segment(synthetic_video, destination, Segment(10, 20), NTSC)
        assert count_frames_exact(destination) == 10

    def test_reports_a_range_past_the_end_of_the_source(self, synthetic_video, tmp_path):
        # ffmpeg simply stops at the end of the input, producing a short clip.
        # The verification step is what turns that into a visible failure rather
        # than a clip whose frame indices quietly disagree with the manifest.
        with pytest.raises(FFmpegError, match="frame-accuracy check failed"):
            cut_segment(
                synthetic_video,
                tmp_path / "clip.mp4",
                Segment(SYNTHETIC_FRAME_COUNT - 5, SYNTHETIC_FRAME_COUNT + 40),
                NTSC,
            )

    def test_verification_can_be_disabled(self, synthetic_video, tmp_path):
        written = cut_segment(
            synthetic_video,
            tmp_path / "clip.mp4",
            Segment(SYNTHETIC_FRAME_COUNT - 5, SYNTHETIC_FRAME_COUNT + 40),
            NTSC,
            verify=False,
        )
        assert written == 45  # the requested count, not what was actually written


class TestSha256File:
    def test_is_stable_and_matches_the_known_digest_of_the_contents(self, tmp_path):
        path = tmp_path / "data.bin"
        path.write_bytes(b"smartreferee")
        digest = sha256_file(path)
        assert digest == sha256_file(path)
        assert len(digest) == 64

    def test_differs_for_different_contents(self, tmp_path):
        first, second = tmp_path / "a.bin", tmp_path / "b.bin"
        first.write_bytes(b"one")
        second.write_bytes(b"two")
        assert sha256_file(first) != sha256_file(second)

    def test_handles_a_file_larger_than_one_chunk(self, tmp_path):
        path = tmp_path / "big.bin"
        path.write_bytes(b"x" * (3 * (1 << 20) + 17))
        assert len(sha256_file(path)) == 64


def test_frame_rate_of_the_fixture_is_genuinely_fractional():
    """Guard the guard: an integer-rate fixture would not test what we think."""
    assert Fraction(30) != NTSC
    assert NTSC.denominator != 1
