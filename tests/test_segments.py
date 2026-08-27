"""Tests for frame-interval construction and shaping.

All integer arithmetic, so the awkward cases -- padding that runs off the end of
the video, padding that makes neighbours collide, duplicate rows in a hand-edited
sheet -- are all reachable without touching a video file.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction

import pytest

from smartref.segments import (
    Segment,
    filter_by_duration,
    merge_overlapping,
    pad_segments,
    segments_from_cuts,
    total_frames_covered,
)

NTSC = Fraction(30000, 1001)


class TestSegment:
    def test_frame_count_is_the_half_open_length(self):
        assert Segment(10, 40).frame_count == 30

    def test_rejects_empty_and_inverted_ranges(self):
        with pytest.raises(ValueError):
            Segment(10, 10)
        with pytest.raises(ValueError):
            Segment(40, 10)

    def test_rejects_negative_start(self):
        with pytest.raises(ValueError):
            Segment(-1, 10)

    def test_is_frozen(self):
        # Immutability is what makes it safe to share segments between pipeline
        # stages without defensive copying.
        with pytest.raises(dataclasses.FrozenInstanceError):
            Segment(0, 10).start_frame = 5  # type: ignore[misc]

    def test_sorts_by_start_then_end(self):
        segments = [Segment(50, 60), Segment(0, 100), Segment(0, 10)]
        assert sorted(segments) == [Segment(0, 10), Segment(0, 100), Segment(50, 60)]

    def test_duration_uses_the_exact_frame_rate(self):
        assert Segment(0, 30000).duration_seconds(NTSC) == Fraction(1001)

    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            ((0, 10), (10, 20), False),  # adjacent, sharing only the boundary index
            ((0, 10), (9, 20), True),
            ((0, 100), (10, 20), True),
            ((0, 10), (20, 30), False),
        ],
    )
    def test_overlap_detection(self, a, b, expected):
        assert Segment(*a).overlaps(Segment(*b)) is expected
        assert Segment(*b).overlaps(Segment(*a)) is expected

    def test_clamped_confines_to_the_video(self):
        assert Segment(0, 100).clamped(min_frame=10, max_frame=50) == Segment(10, 50)

    def test_clamped_rejects_a_segment_outside_the_range(self):
        with pytest.raises(ValueError):
            Segment(200, 300).clamped(max_frame=100)

    def test_clamped_preserves_label_and_note(self):
        clamped = Segment(0, 100, label="travel", note="euro step").clamped(max_frame=50)
        assert clamped.label == "travel"
        assert clamped.note == "euro step"


class TestSegmentsFromCuts:
    def test_partitions_the_whole_video(self):
        segments = segments_from_cuts([100, 250], 400)
        assert segments == [Segment(0, 100), Segment(100, 250), Segment(250, 400)]

    def test_no_cuts_yields_one_segment(self):
        assert segments_from_cuts([], 400) == [Segment(0, 400)]

    def test_ignores_cuts_at_the_boundaries(self):
        # A cut at frame 0 or at the end would otherwise produce an empty segment.
        assert segments_from_cuts([0, 200, 400], 400) == [
            Segment(0, 200),
            Segment(200, 400),
        ]

    def test_collapses_duplicate_and_unsorted_cuts(self):
        assert segments_from_cuts([200, 100, 200], 400) == [
            Segment(0, 100),
            Segment(100, 200),
            Segment(200, 400),
        ]

    def test_output_is_contiguous_and_covers_everything(self):
        segments = segments_from_cuts([37, 91, 233], 500)
        assert segments[0].start_frame == 0
        assert segments[-1].end_frame == 500
        for left, right in zip(segments, segments[1:], strict=False):
            assert left.end_frame == right.start_frame
        assert sum(s.frame_count for s in segments) == 500

    def test_rejects_a_cut_outside_the_video(self):
        with pytest.raises(ValueError):
            segments_from_cuts([500], 400)

    def test_rejects_non_positive_length(self):
        with pytest.raises(ValueError):
            segments_from_cuts([], 0)


class TestPadSegments:
    def test_pads_a_lone_segment_on_both_sides(self):
        padded = pad_segments(
            [Segment(100, 200)], pre_frames=10, post_frames=20, total_frames=1000
        )
        assert padded == [Segment(90, 220)]

    def test_clamps_padding_to_the_video_bounds(self):
        padded = pad_segments(
            [Segment(5, 90)], pre_frames=30, post_frames=30, total_frames=100
        )
        assert padded == [Segment(0, 100)]

    def test_shares_the_gap_between_neighbours(self):
        # A 10-frame gap with 20 frames of padding requested on each side: the
        # padding meets in the middle rather than overlapping.
        padded = pad_segments(
            [Segment(0, 50), Segment(60, 110)],
            pre_frames=20,
            post_frames=20,
            total_frames=200,
        )
        assert padded == [Segment(0, 55), Segment(55, 130)]
        assert not padded[0].overlaps(padded[1])

    def test_adjacent_segments_gain_nothing_between_them(self):
        # Shot detection produces a contiguous partition. There is no gap to grow
        # into, so the shared boundary must not move; the outer edges still pad.
        padded = pad_segments(
            [Segment(0, 100), Segment(100, 200)],
            pre_frames=10,
            post_frames=10,
            total_frames=300,
        )
        assert padded == [Segment(0, 100), Segment(100, 210)]

    def test_overlap_is_allowed_when_explicitly_requested(self):
        padded = pad_segments(
            [Segment(0, 50), Segment(60, 110)],
            pre_frames=20,
            post_frames=20,
            total_frames=200,
            prevent_overlap=False,
        )
        assert padded == [Segment(0, 70), Segment(40, 130)]
        assert padded[0].overlaps(padded[1])

    def test_leaves_pre_existing_overlap_alone(self):
        # If the input already overlapped there is no honest boundary to recover,
        # so padding must not invent one.
        padded = pad_segments(
            [Segment(0, 100), Segment(50, 150)],
            pre_frames=5,
            post_frames=5,
            total_frames=300,
        )
        assert padded[0].start_frame == 0
        assert padded[1].end_frame == 155

    def test_zero_padding_is_a_no_op(self):
        segments = [Segment(0, 50), Segment(60, 110)]
        assert pad_segments(segments, total_frames=200) == segments

    def test_output_is_sorted_regardless_of_input_order(self):
        padded = pad_segments([Segment(100, 150), Segment(0, 50)], total_frames=200)
        assert padded == [Segment(0, 50), Segment(100, 150)]

    def test_preserves_labels_through_padding(self):
        padded = pad_segments(
            [Segment(100, 200, label="travel", note="drive")],
            pre_frames=10,
            total_frames=1000,
        )
        assert padded[0].label == "travel"
        assert padded[0].note == "drive"

    @pytest.mark.parametrize(("pre", "post"), [(-1, 0), (0, -1)])
    def test_rejects_negative_padding(self, pre, post):
        with pytest.raises(ValueError):
            pad_segments(
                [Segment(0, 10)], pre_frames=pre, post_frames=post, total_frames=100
            )


class TestFilterByDuration:
    def test_drops_short_segments(self):
        segments = [Segment(0, 5), Segment(10, 100)]
        assert filter_by_duration(segments, min_frames=30) == [Segment(10, 100)]

    def test_drops_long_segments(self):
        segments = [Segment(0, 5), Segment(10, 500)]
        assert filter_by_duration(segments, max_frames=100) == [Segment(0, 5)]

    def test_bounds_are_inclusive(self):
        segments = [Segment(0, 30)]
        assert filter_by_duration(segments, min_frames=30, max_frames=30) == segments

    def test_no_bounds_keeps_everything(self):
        segments = [Segment(0, 5), Segment(10, 500)]
        assert filter_by_duration(segments) == segments

    def test_rejects_inverted_bounds(self):
        with pytest.raises(ValueError):
            filter_by_duration([Segment(0, 10)], min_frames=100, max_frames=10)

    def test_rejects_negative_minimum(self):
        with pytest.raises(ValueError):
            filter_by_duration([Segment(0, 10)], min_frames=-1)


class TestMergeOverlapping:
    def test_merges_overlapping_segments(self):
        merged = merge_overlapping([Segment(0, 100), Segment(50, 150)])
        assert merged == [Segment(0, 150)]

    def test_leaves_disjoint_segments_alone(self):
        segments = [Segment(0, 50), Segment(100, 150)]
        assert merge_overlapping(segments) == segments

    def test_bridges_a_small_gap_when_asked(self):
        merged = merge_overlapping([Segment(0, 50), Segment(55, 100)], gap_frames=10)
        assert merged == [Segment(0, 100)]

    def test_merges_a_segment_fully_inside_another(self):
        merged = merge_overlapping([Segment(0, 200), Segment(50, 100)])
        assert merged == [Segment(0, 200)]

    def test_keeps_the_first_contributor_label(self):
        merged = merge_overlapping(
            [Segment(0, 100, label="travel"), Segment(50, 150, label="legal")]
        )
        assert merged[0].label == "travel"

    def test_empty_input(self):
        assert merge_overlapping([]) == []

    def test_rejects_negative_gap(self):
        with pytest.raises(ValueError):
            merge_overlapping([Segment(0, 10)], gap_frames=-1)


class TestTotalFramesCovered:
    def test_sums_disjoint_segments(self):
        assert total_frames_covered([Segment(0, 50), Segment(100, 150)]) == 100

    def test_counts_overlapping_frames_once(self):
        assert total_frames_covered([Segment(0, 100), Segment(50, 150)]) == 150

    def test_empty_input(self):
        assert total_frames_covered([]) == 0
