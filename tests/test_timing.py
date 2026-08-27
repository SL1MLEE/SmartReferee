"""Tests for frame/time arithmetic.

The cases that matter are the fractional-rate ones. At exactly 30 fps almost any
implementation works; 30000/1001 is where naive float arithmetic drifts, and
drift is what would silently misalign an annotation from the pose row it points
at.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from smartref.timing import (
    format_timecode,
    frame_to_seconds,
    frames_to_duration_string,
    parse_frame_rate,
    parse_timecode,
    seconds_to_frame,
    seek_seconds_for_frame,
)

NTSC = Fraction(30000, 1001)  # nominal 29.97
PAL = Fraction(25)
FILM = Fraction(24000, 1001)  # nominal 23.976


class TestParseFrameRate:
    def test_parses_rational_string(self):
        assert parse_frame_rate("30000/1001") == NTSC

    def test_parses_integer_string(self):
        assert parse_frame_rate("25") == PAL

    @pytest.mark.parametrize(
        ("nominal", "exact"),
        [(29.97, NTSC), (23.976, FILM), (59.94, Fraction(60000, 1001))],
    )
    def test_snaps_rounded_float_to_exact_ntsc_rational(self, nominal, exact):
        # A float like 29.97 is a display value, not the real rate. Taking it
        # literally would drift by a frame roughly every 33 seconds.
        assert parse_frame_rate(nominal) == exact

    def test_leaves_exact_integer_rates_alone(self):
        assert parse_frame_rate(30.0) == Fraction(30)
        assert parse_frame_rate(60) == Fraction(60)

    def test_passes_through_fraction(self):
        assert parse_frame_rate(NTSC) is NTSC

    @pytest.mark.parametrize("bad", ["0/0", "", "   ", "abc", "30/0"])
    def test_rejects_unusable_strings(self, bad):
        # ffprobe emits "0/0" when it cannot determine a stream's rate; treating
        # that as a number would produce a division by zero much further away.
        with pytest.raises(ValueError):
            parse_frame_rate(bad)

    @pytest.mark.parametrize("bad", [0, -30, "-30/1"])
    def test_rejects_non_positive_rates(self, bad):
        with pytest.raises(ValueError):
            parse_frame_rate(bad)

    def test_rejects_wrong_type(self):
        with pytest.raises(TypeError):
            parse_frame_rate(None)


class TestFrameToSeconds:
    def test_frame_zero_is_time_zero(self):
        assert frame_to_seconds(0, NTSC) == 0

    def test_is_exact_at_fractional_rates(self):
        # 30000/1001 fps means frame 30000 lands at exactly 1001 seconds. A float
        # implementation lands near it, not on it.
        assert frame_to_seconds(30000, NTSC) == Fraction(1001)

    def test_no_drift_over_long_durations(self):
        # One hour of NTSC video. Computing at 30.0 fps instead would place this
        # frame 3.6 seconds -- about 108 frames -- away from the truth.
        one_hour_of_frames = 107892
        exact = frame_to_seconds(one_hour_of_frames, NTSC)
        naive = one_hour_of_frames / 30.0
        assert abs(float(exact) - 3600.0) < 0.05
        assert abs(naive - 3600.0) > 3.0

    def test_rejects_negative_frames(self):
        with pytest.raises(ValueError):
            frame_to_seconds(-1, NTSC)


class TestSecondsToFrame:
    def test_floors_within_a_frame_interval(self):
        # Frame N covers [N/fps, (N+1)/fps), so an instant partway through frame
        # 59 is still frame 59.
        assert seconds_to_frame(Fraction(59, 30) + Fraction(1, 100), Fraction(30)) == 59

    def test_boundary_belongs_to_the_later_frame(self):
        assert seconds_to_frame(2.0, Fraction(30)) == 60

    def test_float_input_does_not_fall_off_the_boundary(self):
        # Fraction(2.0) via binary float is 2 exactly, but going through str()
        # protects values that are not exactly representable, like 0.1.
        assert seconds_to_frame(0.1, Fraction(30)) == 3

    def test_round_trips_with_frame_to_seconds(self):
        for frame in (0, 1, 29, 30, 1000, 107891):
            seconds = frame_to_seconds(frame, NTSC)
            assert seconds_to_frame(seconds, NTSC) == frame

    def test_rejects_negative_time(self):
        with pytest.raises(ValueError):
            seconds_to_frame(-0.5, NTSC)


class TestSeekSecondsForFrame:
    """The seek must make the wanted frame the first one ffmpeg keeps.

    ffmpeg keeps frames whose timestamp is ``>= target``, so a valid target lies
    in the half-open window ``((frame - 1)/fps, frame/fps]``: above it the wanted
    frame is dropped, at or below the lower bound its predecessor tags along.
    ``tests/test_video.py`` verifies the same property against real ffmpeg.
    """

    def test_targets_half_a_frame_before_the_boundary(self):
        assert seek_seconds_for_frame(1, Fraction(30)) == pytest.approx(1 / 60)
        assert seek_seconds_for_frame(2, Fraction(30)) == pytest.approx(1 / 20)

    def test_frame_zero_clamps_to_the_start_of_the_video(self):
        # Frame 0 has no predecessor to exclude, and a negative seek is invalid.
        assert seek_seconds_for_frame(0, NTSC) == 0.0

    @pytest.mark.parametrize("fps", [Fraction(30), NTSC, PAL, FILM])
    @pytest.mark.parametrize("frame", [1, 2, 100, 4999, 107891])
    def test_seek_lands_inside_the_legal_window(self, fps, frame):
        seek = Fraction(str(seek_seconds_for_frame(frame, fps)))
        assert frame_to_seconds(frame - 1, fps) < seek <= frame_to_seconds(frame, fps)

    @pytest.mark.parametrize("fps", [Fraction(30), NTSC, PAL, FILM])
    @pytest.mark.parametrize("frame", [1, 2, 100, 4999, 107891])
    def test_seek_does_not_reach_the_wanted_frames_own_interval(self, fps, frame):
        # Aiming inside the wanted frame's interval is the bug this guards
        # against: ffmpeg would discard that frame and start the clip one late.
        assert seconds_to_frame(seek_seconds_for_frame(frame, fps), fps) == frame - 1


class TestFormatTimecode:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0, "00:00:00.000"),
            (1.5, "00:00:01.500"),
            (61.25, "00:01:01.250"),
            (3661.001, "01:01:01.001"),
            (7200, "02:00:00.000"),
        ],
    )
    def test_formats_expected_values(self, seconds, expected):
        assert format_timecode(seconds) == expected

    def test_rounds_up_across_the_minute_boundary(self):
        # Truncating instead of rounding would give 00:00:59.999 here, which then
        # reads back as a different frame.
        assert format_timecode(59.99999) == "00:01:00.000"

    def test_honours_decimal_places(self):
        assert format_timecode(1.4, decimals=0) == "00:00:01"
        assert format_timecode(1.5, decimals=1) == "00:00:01.5"
        assert format_timecode(1.25, decimals=2) == "00:00:01.25"

    def test_rounds_half_up_at_the_requested_precision(self):
        # Half-up, not banker's rounding: 1.5s at whole-second precision is 2s.
        assert format_timecode(1.5, decimals=0) == "00:00:02"
        assert format_timecode(2.5, decimals=0) == "00:00:03"

    def test_accepts_exact_fractions(self):
        assert format_timecode(Fraction(1001, 30000) * 30) == "00:00:01.001"

    def test_rejects_negative_time(self):
        with pytest.raises(ValueError):
            format_timecode(-1)


class TestParseTimecode:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("83.5", Fraction(167, 2)),
            ("1:23.5", Fraction(167, 2)),
            ("01:23.5", Fraction(167, 2)),
            ("00:01:23.500", Fraction(167, 2)),
            ("0", Fraction(0)),
            ("  2:00  ", Fraction(120)),
            ("1:00:00", Fraction(3600)),
        ],
    )
    def test_parses_the_forms_a_video_player_shows(self, text, expected):
        assert parse_timecode(text) == expected

    def test_round_trips_through_format(self):
        for seconds in ("0", "1.5", "61.25", "3661.001"):
            formatted = format_timecode(Fraction(seconds))
            assert parse_timecode(formatted) == Fraction(seconds)

    @pytest.mark.parametrize("bad", ["", "abc", "1:2:3:4", "1:70", "1:2:70", "-5"])
    def test_rejects_malformed_input(self, bad):
        with pytest.raises(ValueError):
            parse_timecode(bad)

    def test_bare_seconds_may_exceed_sixty(self):
        # "83.5" is a legitimate way to write 83.5 seconds; only a component with
        # a larger unit above it is range-checked.
        assert parse_timecode("83.5") == Fraction(167, 2)

    def test_rejects_wrong_type(self):
        with pytest.raises(TypeError):
            parse_timecode(90)


def test_frames_to_duration_string():
    assert frames_to_duration_string(30, Fraction(30)) == "1.00s"
    assert frames_to_duration_string(30, NTSC) == "1.00s"
    assert frames_to_duration_string(45, Fraction(30)) == "1.50s"
