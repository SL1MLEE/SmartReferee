"""Tests for reading and writing the segment CSV.

The interesting logic is the reconciliation rule in
:func:`smartref.strategies.load_timestamp_segments`: the file carries both exact
frame indices and their timecode view, and a human may edit either. Getting this
wrong silently discards someone's boundary correction, which is the kind of bug
that only shows up as unexplained noise in the labels much later.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from smartref.segments import Segment
from smartref.strategies import (
    SegmentSourceError,
    load_timestamp_segments,
    write_segments_csv,
)

NTSC = Fraction(30000, 1001)
EXACT_30 = Fraction(30)


def write_csv(tmp_path, text: str):
    """Write a CSV fixture and return its path."""
    path = tmp_path / "segments.csv"
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


class TestLoadFromTimecodes:
    def test_reads_timecode_only_rows(self, tmp_path):
        path = write_csv(
            tmp_path,
            """
            start,end
            0:01.000,0:02.000
            0:10.000,0:11.000
            """,
        )
        segments = load_timestamp_segments(path, fps=EXACT_30, total_frames=1000)
        assert segments == [Segment(30, 60), Segment(300, 330)]

    def test_accepts_bare_seconds(self, tmp_path):
        path = write_csv(tmp_path, "start,end\n1,2")
        assert load_timestamp_segments(path, fps=EXACT_30, total_frames=1000) == [
            Segment(30, 60)
        ]

    def test_carries_label_and_note_through(self, tmp_path):
        path = write_csv(
            tmp_path,
            """
            start,end,label,note
            0:01.000,0:02.000,travel,clear euro step
            """,
        )
        segment = load_timestamp_segments(path, fps=EXACT_30, total_frames=1000)[0]
        assert segment.label == "travel"
        assert segment.note == "clear euro step"

    def test_sorts_rows_by_start(self, tmp_path):
        path = write_csv(tmp_path, "start,end\n0:10,0:11\n0:01,0:02")
        segments = load_timestamp_segments(path, fps=EXACT_30, total_frames=1000)
        assert [s.start_frame for s in segments] == [30, 300]

    def test_skips_blank_lines(self, tmp_path):
        path = write_csv(tmp_path, "start,end\n0:01,0:02\n,\n0:10,0:11")
        assert len(load_timestamp_segments(path, fps=EXACT_30, total_frames=1000)) == 2

    def test_tolerates_a_utf8_bom(self, tmp_path):
        # Excel writes a BOM, and a solo labeller will be editing these in Excel.
        path = tmp_path / "segments.csv"
        path.write_text("﻿start,end\n0:01,0:02\n", encoding="utf-8")
        assert load_timestamp_segments(path, fps=EXACT_30, total_frames=1000) == [
            Segment(30, 60)
        ]

    def test_is_case_insensitive_about_headers(self, tmp_path):
        path = write_csv(tmp_path, "Start,END\n0:01,0:02")
        assert load_timestamp_segments(path, fps=EXACT_30, total_frames=1000) == [
            Segment(30, 60)
        ]


class TestLoadFromFrames:
    def test_reads_frame_only_rows(self, tmp_path):
        path = write_csv(tmp_path, "start_frame,end_frame\n100,250")
        assert load_timestamp_segments(path, fps=NTSC, total_frames=1000) == [
            Segment(100, 250)
        ]

    def test_rejects_an_inverted_frame_range(self, tmp_path):
        path = write_csv(tmp_path, "start_frame,end_frame\n250,100")
        with pytest.raises(SegmentSourceError, match="line 2"):
            load_timestamp_segments(path, fps=NTSC, total_frames=1000)

    def test_rejects_a_malformed_frame_index(self, tmp_path):
        path = write_csv(tmp_path, "start_frame,end_frame\nabc,100")
        with pytest.raises(SegmentSourceError, match="line 2"):
            load_timestamp_segments(path, fps=NTSC, total_frames=1000)


class TestTimecodeFrameReconciliation:
    """The rule: frames win because they are exact, unless the timecode moved."""

    def test_uses_the_exact_frame_when_the_columns_agree(self, tmp_path):
        # This is what an unedited exported file looks like. Frame 100 at NTSC is
        # 3.33667s; the timecode is a rounded view of it, so the frame wins and
        # the round trip is lossless.
        path = write_csv(
            tmp_path,
            """
            start,end,start_frame,end_frame
            00:00:03.337,00:00:08.342,100,250
            """,
        )
        assert load_timestamp_segments(path, fps=NTSC, total_frames=1000) == [
            Segment(100, 250)
        ]

    def test_honours_a_hand_edited_timecode(self, tmp_path):
        # Someone scrubbed the video, decided the play starts at 5s, and typed it
        # in without touching the frame column. Their edit must win.
        path = write_csv(
            tmp_path,
            """
            start,end,start_frame,end_frame
            00:00:05.000,00:00:08.342,100,250
            """,
        )
        segments = load_timestamp_segments(path, fps=NTSC, total_frames=1000)
        assert segments[0].start_frame == 149  # 5s at 30000/1001 fps

    def test_a_one_frame_disagreement_is_treated_as_rounding(self, tmp_path):
        path = write_csv(
            tmp_path,
            """
            start,end,start_frame,end_frame
            00:00:03.370,00:00:08.342,101,250
            """,
        )
        # 3.370s floors to frame 100, one below the stated 101. That is rounding
        # noise in the timecode, not an edit, so the exact frame index stands.
        assert load_timestamp_segments(path, fps=NTSC, total_frames=1000) == [
            Segment(101, 250)
        ]

    def test_falls_back_to_frames_when_the_timecode_cell_is_empty(self, tmp_path):
        path = write_csv(
            tmp_path,
            """
            start,end,start_frame,end_frame
            ,,100,250
            """,
        )
        assert load_timestamp_segments(path, fps=NTSC, total_frames=1000) == [
            Segment(100, 250)
        ]

    def test_falls_back_to_timecodes_when_the_frame_cell_is_empty(self, tmp_path):
        # Adding a row by hand to an exported file means leaving the frame
        # columns blank, which has to work.
        path = write_csv(
            tmp_path,
            """
            start,end,start_frame,end_frame
            00:00:01.000,00:00:02.000,,
            """,
        )
        assert load_timestamp_segments(path, fps=EXACT_30, total_frames=1000) == [
            Segment(30, 60)
        ]


class TestLoadValidation:
    def test_rejects_a_missing_file(self, tmp_path):
        with pytest.raises(SegmentSourceError, match="no segment file"):
            load_timestamp_segments(tmp_path / "absent.csv", fps=NTSC, total_frames=100)

    def test_rejects_an_empty_file(self, tmp_path):
        path = tmp_path / "segments.csv"
        path.write_text("", encoding="utf-8")
        with pytest.raises(SegmentSourceError, match="empty"):
            load_timestamp_segments(path, fps=NTSC, total_frames=100)

    def test_rejects_a_file_with_no_usable_columns(self, tmp_path):
        path = write_csv(tmp_path, "foo,bar\n1,2")
        with pytest.raises(SegmentSourceError, match="needs either"):
            load_timestamp_segments(path, fps=NTSC, total_frames=100)

    def test_rejects_a_file_with_only_a_header(self, tmp_path):
        path = write_csv(tmp_path, "start,end")
        with pytest.raises(SegmentSourceError, match="no segment rows"):
            load_timestamp_segments(path, fps=NTSC, total_frames=100)

    def test_rejects_a_row_starting_past_the_end_of_the_video(self, tmp_path):
        path = write_csv(tmp_path, "start_frame,end_frame\n5000,5100")
        with pytest.raises(SegmentSourceError, match="past the end"):
            load_timestamp_segments(path, fps=NTSC, total_frames=1000)

    def test_clamps_a_row_that_runs_past_the_end(self, tmp_path):
        path = write_csv(tmp_path, "start_frame,end_frame\n900,5000")
        assert load_timestamp_segments(path, fps=NTSC, total_frames=1000) == [
            Segment(900, 1000)
        ]

    def test_rejects_an_inverted_timecode_range(self, tmp_path):
        path = write_csv(tmp_path, "start,end\n0:10,0:05")
        with pytest.raises(SegmentSourceError, match="line 2"):
            load_timestamp_segments(path, fps=NTSC, total_frames=1000)

    def test_error_names_the_offending_line(self, tmp_path):
        path = write_csv(tmp_path, "start,end\n0:01,0:02\n0:03,0:04\n0:10,0:05")
        with pytest.raises(SegmentSourceError, match="line 4"):
            load_timestamp_segments(path, fps=NTSC, total_frames=1000)


class TestWriteSegmentsCsv:
    def test_round_trips_exactly(self, tmp_path):
        # The export/hand-correct/cut loop depends on this: exporting and
        # re-reading without editing must return the identical frame ranges.
        original = [
            Segment(100, 250, label="travel", note="euro step"),
            Segment(900, 1200),
        ]
        path = write_segments_csv(tmp_path / "segments.csv", original, fps=NTSC)
        assert load_timestamp_segments(path, fps=NTSC, total_frames=5000) == original

    @pytest.mark.parametrize("fps", [EXACT_30, NTSC, Fraction(25), Fraction(24000, 1001)])
    def test_round_trips_at_every_frame_rate(self, tmp_path, fps):
        original = [Segment(start, start + 47) for start in (0, 1, 99, 1000, 12345)]
        path = write_segments_csv(tmp_path / "segments.csv", original, fps=fps)
        assert load_timestamp_segments(path, fps=fps, total_frames=100000) == original

    def test_writes_a_header_and_one_row_per_segment(self, tmp_path):
        path = write_segments_csv(
            tmp_path / "segments.csv", [Segment(0, 30), Segment(60, 90)], fps=EXACT_30
        )
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3
        assert lines[0].startswith("start,end,start_frame,end_frame")

    def test_writes_human_readable_timecodes(self, tmp_path):
        path = write_segments_csv(
            tmp_path / "segments.csv", [Segment(30, 60)], fps=EXACT_30
        )
        assert "00:00:01.000" in path.read_text(encoding="utf-8")

    def test_sorts_output_by_start(self, tmp_path):
        path = write_segments_csv(
            tmp_path / "segments.csv", [Segment(300, 330), Segment(30, 60)], fps=EXACT_30
        )
        rows = path.read_text(encoding="utf-8").strip().splitlines()[1:]
        assert rows[0].startswith("00:00:01.000")

    def test_creates_parent_directories(self, tmp_path):
        path = write_segments_csv(
            tmp_path / "a" / "b" / "segments.csv", [Segment(0, 30)], fps=EXACT_30
        )
        assert path.exists()
