"""Tests for the annotation schema, store, and review state machine.

All pure -- no display and no ffmpeg. The interactive loop in
``smartref.annotate`` is a thin shell over :func:`handle_command` and
:class:`ClipReviewState`, so driving those directly covers the keybinding and
tagging behaviour without a window server.

The properties worth protecting here are the ones that would quietly corrupt a
labelling session: a frame index that does not exist in the clip, a step with no
gather to count from, and a resumed session that either re-labels finished work
or skips unfinished work.
"""

from __future__ import annotations

import csv
from fractions import Fraction

import pytest

from smartref.annotate import (
    JUMP_FRAMES,
    Action,
    AnnotationRunError,
    ClipFrameBuffer,
    ClipReviewState,
    Command,
    clips_to_annotate,
    command_for_key,
    handle_command,
)
from smartref.annotations import (
    ANNOTATION_CSV_FIELDS,
    MAX_STEPS_AFTER_GATHER,
    AnnotationError,
    AnnotationEvent,
    AnnotationStore,
    EventType,
    Foot,
    sort_events,
    steps_since_gather,
    validate_event,
)
from smartref.manifest import ClipManifest, ClipRecord

from .conftest import SYNTHETIC_FRAME_COUNT, decode_frame_index, requires_ffmpeg

NTSC = Fraction(30000, 1001)
CLIP_FRAMES = 60


def make_clip(clip_id: str = "game_000100_000160", frame_count: int = CLIP_FRAMES):
    """A ClipRecord standing in for one produced by Stage 1."""
    return ClipRecord(
        clip_id=clip_id,
        path=f"{clip_id}.mp4",
        source_video="data/raw/game.mp4",
        source_sha256="a" * 64,
        source_start_frame=100,
        source_end_frame=100 + frame_count,
        frame_count=frame_count,
        fps=NTSC,
        width=1920,
        height=1080,
        strategy="timestamps",
    )


def make_manifest(*clips) -> ClipManifest:
    """A manifest wrapping the given clips."""
    return ClipManifest(
        source_video="data/raw/game.mp4",
        source_sha256="a" * 64,
        fps=NTSC,
        source_frame_count=10000,
        clips=list(clips or [make_clip()]),
    )


def event(**overrides) -> AnnotationEvent:
    """A valid AnnotationEvent, overriding only what a test cares about."""
    defaults = dict(
        clip_id="game_000100_000160",
        event=EventType.GATHER,
        frame=10,
        player_id="1",
        foot=None,
        note=None,
    )
    defaults.update(overrides)
    return AnnotationEvent(**defaults)


@pytest.fixture
def store(tmp_path) -> AnnotationStore:
    """An empty annotation store backed by a real file."""
    return AnnotationStore.open(tmp_path / "annotations" / "events.csv")


# --------------------------------------------------------------------------
# Schema and CSV round-trip
# --------------------------------------------------------------------------


class TestAnnotationEvent:
    def test_round_trips_through_a_csv_row(self):
        original = event(event=EventType.STEP, foot=Foot.RIGHT, note="clear contact")
        assert AnnotationEvent.from_row(original.to_row()) == original

    def test_round_trips_with_a_blank_foot(self):
        original = event()
        assert AnnotationEvent.from_row(original.to_row()) == original
        assert original.to_row()["foot"] == ""

    def test_row_uses_the_declared_columns(self):
        assert set(event().to_row()) == set(ANNOTATION_CSV_FIELDS)

    def test_rejects_a_negative_frame(self):
        with pytest.raises(ValueError):
            event(frame=-1)

    def test_rejects_an_empty_player_id(self):
        with pytest.raises(ValueError):
            event(player_id="  ")

    def test_rejects_a_player_id_containing_separators(self):
        with pytest.raises(ValueError):
            event(player_id="1,2")

    def test_is_frozen(self):
        import dataclasses

        with pytest.raises(dataclasses.FrozenInstanceError):
            event().frame = 5  # type: ignore[misc]

    @pytest.mark.parametrize("bad", ["travelling", "", "GATHERED"])
    def test_rejects_an_unknown_event_name(self, bad):
        with pytest.raises(AnnotationError, match="event"):
            AnnotationEvent.from_row({**event().to_row(), "event": bad})

    def test_rejects_an_unknown_foot(self):
        with pytest.raises(AnnotationError, match="foot"):
            AnnotationEvent.from_row({**event().to_row(), "foot": "middle"})

    def test_rejects_a_non_integer_frame(self):
        with pytest.raises(AnnotationError, match="not an integer"):
            AnnotationEvent.from_row({**event().to_row(), "frame": "12.5"})

    def test_parses_case_insensitively(self):
        row = {**event().to_row(), "event": "GATHER", "foot": ""}
        assert AnnotationEvent.from_row(row).event is EventType.GATHER

    def test_sorts_by_clip_then_player_then_frame(self):
        events = [
            event(frame=30, player_id="2"),
            event(frame=10, player_id="2"),
            event(frame=20, player_id="1"),
        ]
        ordered = sort_events(events)
        assert [(e.player_id, e.frame) for e in ordered] == [
            ("1", 20),
            ("2", 10),
            ("2", 30),
        ]


class TestStoreRoundTrip:
    def test_new_file_gets_a_header(self, tmp_path):
        path = tmp_path / "nested" / "events.csv"
        AnnotationStore.open(path)
        assert path.exists()
        assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(
            ANNOTATION_CSV_FIELDS
        )

    def test_appended_events_survive_a_reopen(self, store):
        first = event()
        second = event(event=EventType.STEP, frame=20, foot=Foot.LEFT)
        store.append(first, clip_frame_count=CLIP_FRAMES)
        store.append(second, clip_frame_count=CLIP_FRAMES)

        assert AnnotationStore.open(store.path).events == [first, second]

    def test_append_writes_immediately_rather_than_at_close(self, store):
        # The point of appending per event: a session killed mid-clip keeps what
        # it had. Reading the file from a second handle proves it is on disk now.
        store.append(event(), clip_frame_count=CLIP_FRAMES)
        assert len(AnnotationStore.open(store.path)) == 1

    def test_notes_containing_commas_survive(self, store):
        noted = event(note="euro step, clearly two")
        store.append(noted, clip_frame_count=CLIP_FRAMES)
        assert AnnotationStore.open(store.path).events[0].note == noted.note

    def test_reads_a_hand_written_file(self, tmp_path):
        path = tmp_path / "events.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ANNOTATION_CSV_FIELDS))
            writer.writeheader()
            writer.writerow(
                {
                    "clip_id": "game_000100_000160",
                    "event": "step",
                    "frame": "20",
                    "player_id": "23",
                    "foot": "left",
                    "note": "",
                }
            )
        loaded = AnnotationStore.open(path).events
        assert loaded == [
            AnnotationEvent(
                clip_id="game_000100_000160",
                event=EventType.STEP,
                frame=20,
                player_id="23",
                foot=Foot.LEFT,
            )
        ]

    def test_skips_blank_lines(self, tmp_path):
        path = tmp_path / "events.csv"
        path.write_text(
            ",".join(ANNOTATION_CSV_FIELDS) + "\n"
            "game_000100_000160,gather,10,1,,\n"
            ",,,,,\n",
            encoding="utf-8",
        )
        assert len(AnnotationStore.open(path)) == 1

    def test_rejects_a_file_with_the_wrong_columns(self, tmp_path):
        path = tmp_path / "events.csv"
        path.write_text("clip_id,event,frame\nx,gather,1\n", encoding="utf-8")
        with pytest.raises(AnnotationError, match="schema"):
            AnnotationStore.open(path)

    def test_error_on_a_bad_row_names_the_line(self, tmp_path):
        path = tmp_path / "events.csv"
        path.write_text(
            ",".join(ANNOTATION_CSV_FIELDS) + "\n"
            "game_000100_000160,gather,10,1,,\n"
            "game_000100_000160,somersault,20,1,,\n",
            encoding="utf-8",
        )
        with pytest.raises(AnnotationError, match="line 3"):
            AnnotationStore.open(path)

    def test_undo_removes_the_most_recent_event_for_the_clip(self, store):
        store.append(event(), clip_frame_count=CLIP_FRAMES)
        second = event(event=EventType.STEP, frame=20)
        store.append(second, clip_frame_count=CLIP_FRAMES)

        assert store.undo_last("game_000100_000160") == second
        assert AnnotationStore.open(store.path).events == [event()]

    def test_undo_leaves_other_clips_alone(self, store):
        other = event(clip_id="game_000200_000260")
        store.append(other, clip_frame_count=CLIP_FRAMES)
        store.append(event(), clip_frame_count=CLIP_FRAMES)

        store.undo_last("game_000100_000160")
        assert AnnotationStore.open(store.path).events == [other]

    def test_undo_on_an_unlabelled_clip_returns_none(self, store):
        assert store.undo_last("game_000100_000160") is None

    def test_remove_clip_drops_only_that_clip(self, store):
        keep = event(clip_id="game_000200_000260")
        store.append(event(), clip_frame_count=CLIP_FRAMES)
        store.append(keep, clip_frame_count=CLIP_FRAMES)

        assert store.remove_clip("game_000100_000160") == 1
        assert AnnotationStore.open(store.path).events == [keep]

    def test_rewrite_leaves_no_temporary_file(self, store):
        store.append(event(), clip_frame_count=CLIP_FRAMES)
        store.undo_last("game_000100_000160")
        assert [p.name for p in store.path.parent.iterdir()] == [store.path.name]


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


class TestFrameRangeValidation:
    @pytest.mark.parametrize("frame", [0, 1, CLIP_FRAMES - 1])
    def test_accepts_frames_inside_the_clip(self, frame):
        assert (
            validate_event(event(frame=frame), clip_frame_count=CLIP_FRAMES, existing=[])
            == []
        )

    @pytest.mark.parametrize("frame", [CLIP_FRAMES, CLIP_FRAMES + 1, 10_000])
    def test_rejects_a_frame_past_the_end_of_the_clip(self, frame):
        # The manifest is the authority on how long a clip is. A label past the
        # end would point at a frame the pose extractor will never emit.
        with pytest.raises(AnnotationError, match="outside clip"):
            validate_event(event(frame=frame), clip_frame_count=CLIP_FRAMES, existing=[])

    def test_the_error_names_the_valid_range(self):
        with pytest.raises(AnnotationError, match=f"0-{CLIP_FRAMES - 1}"):
            validate_event(
                event(frame=CLIP_FRAMES), clip_frame_count=CLIP_FRAMES, existing=[]
            )

    def test_rejection_through_the_store_writes_nothing(self, store):
        with pytest.raises(AnnotationError):
            store.append(event(frame=CLIP_FRAMES), clip_frame_count=CLIP_FRAMES)
        assert len(AnnotationStore.open(store.path)) == 0


class TestStepRequiresGather:
    def test_rejects_a_step_with_no_gather_at_all(self):
        with pytest.raises(AnnotationError, match="no gather"):
            validate_event(
                event(event=EventType.STEP, frame=20),
                clip_frame_count=CLIP_FRAMES,
                existing=[],
            )

    def test_rejects_a_step_that_precedes_its_gather(self):
        # A gather later in the clip cannot be what this step is counted from.
        gather = event(frame=30)
        with pytest.raises(AnnotationError, match="no gather"):
            validate_event(
                event(event=EventType.STEP, frame=20),
                clip_frame_count=CLIP_FRAMES,
                existing=[gather],
            )

    def test_accepts_a_step_after_a_gather(self):
        gather = event(frame=10)
        assert (
            validate_event(
                event(event=EventType.STEP, frame=20, foot=Foot.LEFT),
                clip_frame_count=CLIP_FRAMES,
                existing=[gather],
            )
            == []
        )

    def test_accepts_a_step_on_the_gather_frame_itself(self):
        # Landing and gathering on the same frame is legitimate: the rule counts
        # a foot that touches the floor *as* control is gained.
        gather = event(frame=10)
        validate_event(
            event(event=EventType.STEP, frame=10, foot=Foot.LEFT),
            clip_frame_count=CLIP_FRAMES,
            existing=[gather],
        )

    def test_another_players_gather_does_not_authorise_this_step(self):
        # Validation is scoped per player; player 2's gather says nothing about
        # what player 1 is allowed to do.
        gather = event(frame=10, player_id="2")
        with pytest.raises(AnnotationError, match="no gather"):
            validate_event(
                event(event=EventType.STEP, frame=20, player_id="1"),
                clip_frame_count=CLIP_FRAMES,
                existing=[gather],
            )

    def test_another_clips_gather_does_not_authorise_this_step(self):
        gather = event(clip_id="game_000200_000260", frame=10)
        with pytest.raises(AnnotationError, match="no gather"):
            validate_event(
                event(event=EventType.STEP, frame=20),
                clip_frame_count=CLIP_FRAMES,
                existing=[gather],
            )

    def test_a_pivot_without_a_gather_warns_rather_than_rejects(self):
        warnings = validate_event(
            event(event=EventType.PIVOT, frame=20, foot=Foot.LEFT),
            clip_frame_count=CLIP_FRAMES,
            existing=[],
        )
        assert any("pivot" in w for w in warnings)


class TestOtherValidation:
    def test_rejects_a_foot_on_a_gather(self):
        with pytest.raises(AnnotationError, match="gather has no foot"):
            validate_event(
                event(foot=Foot.LEFT), clip_frame_count=CLIP_FRAMES, existing=[]
            )

    def test_rejects_an_exact_duplicate(self, store):
        store.append(event(), clip_frame_count=CLIP_FRAMES)
        with pytest.raises(AnnotationError, match="already has"):
            store.append(event(), clip_frame_count=CLIP_FRAMES)

    def test_the_same_event_for_a_different_player_is_not_a_duplicate(self, store):
        store.append(event(), clip_frame_count=CLIP_FRAMES)
        store.append(event(player_id="2"), clip_frame_count=CLIP_FRAMES)
        assert len(store) == 2

    def test_warns_on_a_step_with_no_foot(self):
        warnings = validate_event(
            event(event=EventType.STEP, frame=20),
            clip_frame_count=CLIP_FRAMES,
            existing=[event(frame=10)],
        )
        assert any("no foot" in w for w in warnings)


class TestStepCountWarning:
    def build(self, count: int) -> list[AnnotationEvent]:
        """A gather followed by ``count`` steps."""
        events = [event(frame=10)]
        for index in range(count):
            events.append(
                event(event=EventType.STEP, frame=20 + index * 5, foot=Foot.LEFT)
            )
        return events

    @pytest.mark.parametrize("count", [1, MAX_STEPS_AFTER_GATHER])
    def test_no_warning_within_the_legal_count(self, count):
        existing = self.build(count - 1)
        warnings = validate_event(
            event(event=EventType.STEP, frame=50, foot=Foot.RIGHT),
            clip_frame_count=CLIP_FRAMES,
            existing=existing,
        )
        assert not any("traveling" in w for w in warnings)

    def test_warns_but_does_not_reject_the_third_step(self):
        # This is the violation the whole project detects, so it must be
        # recordable. A hard rejection here would make travels unlabellable.
        existing = self.build(MAX_STEPS_AFTER_GATHER)
        warnings = validate_event(
            event(event=EventType.STEP, frame=50, foot=Foot.RIGHT),
            clip_frame_count=CLIP_FRAMES,
            existing=existing,
        )
        assert any("traveling" in w for w in warnings)

    def test_the_third_step_is_still_written(self, store):
        for recorded in self.build(MAX_STEPS_AFTER_GATHER):
            store.append(recorded, clip_frame_count=CLIP_FRAMES)
        warnings = store.append(
            event(event=EventType.STEP, frame=50, foot=Foot.RIGHT),
            clip_frame_count=CLIP_FRAMES,
        )
        assert any("traveling" in w for w in warnings)
        assert len(AnnotationStore.open(store.path)) == MAX_STEPS_AFTER_GATHER + 2

    def test_a_second_gather_restarts_the_count(self):
        # Gather, two steps, dribble, gather again: the next step is step one of
        # the new sequence, not step three of the old one.
        existing = [
            *self.build(MAX_STEPS_AFTER_GATHER),
            event(frame=40),  # the re-gather
        ]
        warnings = validate_event(
            event(event=EventType.STEP, frame=45, foot=Foot.RIGHT),
            clip_frame_count=CLIP_FRAMES,
            existing=existing,
        )
        assert not any("traveling" in w for w in warnings)


class TestStepsSinceGather:
    def test_counts_steps_after_the_latest_gather(self):
        events = [
            event(frame=5),
            event(event=EventType.STEP, frame=10),
            event(frame=20),  # re-gather
            event(event=EventType.STEP, frame=25),
            event(event=EventType.STEP, frame=30),
        ]
        assert steps_since_gather(events, player_id="1", upto_frame=30) == 2

    def test_is_zero_without_a_gather(self):
        events = [event(event=EventType.STEP, frame=10)]
        assert steps_since_gather(events, player_id="1", upto_frame=30) == 0

    def test_ignores_other_players(self):
        events = [
            event(frame=5),
            event(event=EventType.STEP, frame=10, player_id="2"),
        ]
        assert steps_since_gather(events, player_id="1", upto_frame=30) == 0

    def test_ignores_steps_after_the_cutoff(self):
        events = [
            event(frame=5),
            event(event=EventType.STEP, frame=10),
            event(event=EventType.STEP, frame=40),
        ]
        assert steps_since_gather(events, player_id="1", upto_frame=20) == 1


# --------------------------------------------------------------------------
# Resume
# --------------------------------------------------------------------------


class TestResume:
    def test_all_clips_are_pending_when_nothing_is_labelled(self, store):
        manifest = make_manifest(make_clip("a"), make_clip("b"))
        assert [c.clip_id for c in clips_to_annotate(manifest, store)] == ["a", "b"]

    def test_labelled_clips_are_skipped(self, store):
        manifest = make_manifest(make_clip("a"), make_clip("b"), make_clip("c"))
        store.append(event(clip_id="b"), clip_frame_count=CLIP_FRAMES)

        assert [c.clip_id for c in clips_to_annotate(manifest, store)] == ["a", "c"]

    def test_a_single_event_is_enough_to_count_as_labelled(self, store):
        manifest = make_manifest(make_clip("a"))
        store.append(event(clip_id="a"), clip_frame_count=CLIP_FRAMES)
        assert clips_to_annotate(manifest, store) == []

    def test_resume_survives_reopening_the_store(self, store):
        manifest = make_manifest(make_clip("a"), make_clip("b"))
        store.append(event(clip_id="a"), clip_frame_count=CLIP_FRAMES)

        reopened = AnnotationStore.open(store.path)
        assert [c.clip_id for c in clips_to_annotate(manifest, reopened)] == ["b"]

    def test_relabel_selects_exactly_the_named_clips(self, store):
        manifest = make_manifest(make_clip("a"), make_clip("b"), make_clip("c"))
        store.append(event(clip_id="a"), clip_frame_count=CLIP_FRAMES)

        pending = clips_to_annotate(manifest, store, relabel=["a", "c"])
        assert [c.clip_id for c in pending] == ["a", "c"]

    def test_relabel_returns_clips_in_manifest_order(self, store):
        manifest = make_manifest(make_clip("a"), make_clip("b"), make_clip("c"))
        pending = clips_to_annotate(manifest, store, relabel=["c", "a"])
        assert [c.clip_id for c in pending] == ["a", "c"]

    def test_relabel_does_not_itself_delete_events(self, store):
        # Selecting is read-only; the caller clears events once a session really
        # starts, so a listing or a failed startup cannot destroy labels.
        manifest = make_manifest(make_clip("a"))
        store.append(event(clip_id="a"), clip_frame_count=CLIP_FRAMES)

        clips_to_annotate(manifest, store, relabel=["a"])
        assert len(AnnotationStore.open(store.path)) == 1

    def test_relabel_rejects_an_unknown_clip_id(self, store):
        manifest = make_manifest(make_clip("a"))
        with pytest.raises(Exception, match="no such clip"):
            clips_to_annotate(manifest, store, relabel=["nope"])


# --------------------------------------------------------------------------
# Review state machine
# --------------------------------------------------------------------------


class TestClipReviewState:
    def test_starts_at_the_first_frame(self):
        assert ClipReviewState(clip=make_clip()).frame == 0

    def test_stepping_stops_at_the_start(self):
        state = ClipReviewState(clip=make_clip())
        state.seek(-5)
        assert state.frame == 0

    def test_stepping_stops_at_the_end(self):
        state = ClipReviewState(clip=make_clip())
        state.seek(CLIP_FRAMES * 2)
        assert state.frame == CLIP_FRAMES - 1

    def test_timecode_uses_the_exact_frame_rate(self):
        state = ClipReviewState(clip=make_clip(), frame=30)
        # 30 frames at 30000/1001 fps is 1.001s, not 1.000s.
        assert state.timecode == "00:00:01.001"

    def test_playback_advances_then_stops_at_the_end(self):
        state = ClipReviewState(clip=make_clip(), frame=CLIP_FRAMES - 2, playing=True)
        assert state.advance_playback() is True
        assert state.advance_playback() is False
        assert not state.playing


class TestKeymap:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("j", Command.PREV_FRAME),
            ("k", Command.NEXT_FRAME),
            ("J", Command.PREV_JUMP),
            ("K", Command.NEXT_JUMP),
            (" ", Command.PLAY_PAUSE),
            ("g", Command.TAG_GATHER),
            ("s", Command.TAG_STEP),
            ("p", Command.TAG_PIVOT),
            ("u", Command.UNDO),
            ("n", Command.NEXT_CLIP),
            ("q", Command.QUIT),
        ],
    )
    def test_documented_keys_are_bound(self, key, expected):
        assert command_for_key(ord(key)) is expected

    def test_unbound_keys_resolve_to_nothing(self):
        assert command_for_key(ord("z")) is None

    def test_arrow_keys_are_bound_where_known(self):
        assert command_for_key(65361) is Command.PREV_FRAME
        assert command_for_key(65363) is Command.NEXT_FRAME


class TestHandleCommand:
    def state(self):
        return ClipReviewState(clip=make_clip())

    def test_navigation_moves_by_one_and_by_ten(self, store):
        state = self.state()
        handle_command(state, Command.NEXT_JUMP, store)
        assert state.frame == JUMP_FRAMES
        handle_command(state, Command.PREV_FRAME, store)
        assert state.frame == JUMP_FRAMES - 1

    def test_first_and_last_frame(self, store):
        state = self.state()
        handle_command(state, Command.LAST_FRAME, store)
        assert state.frame == CLIP_FRAMES - 1
        handle_command(state, Command.FIRST_FRAME, store)
        assert state.frame == 0

    def test_navigating_stops_playback(self, store):
        state = self.state()
        state.playing = True
        handle_command(state, Command.NEXT_FRAME, store)
        assert not state.playing

    def test_play_at_the_end_restarts_from_the_beginning(self, store):
        state = self.state()
        state.goto(CLIP_FRAMES - 1)
        handle_command(state, Command.PLAY_PAUSE, store)
        assert state.playing
        assert state.frame == 0

    def test_quit_and_next_clip_return_their_actions(self, store):
        assert handle_command(self.state(), Command.QUIT, store) is Action.QUIT
        assert handle_command(self.state(), Command.NEXT_CLIP, store) is Action.NEXT_CLIP

    def test_foot_mode_changes_what_gets_recorded(self, store):
        state = self.state()
        handle_command(state, Command.TAG_GATHER, store)
        state.goto(20)
        handle_command(state, Command.FOOT_RIGHT, store)
        handle_command(state, Command.TAG_STEP, store)

        recorded = store.events_for_clip(state.clip.clip_id)[-1]
        assert recorded.event is EventType.STEP
        assert recorded.foot is Foot.RIGHT

    def test_a_gather_never_carries_the_active_foot(self, store):
        # The foot mode is for contacts; a gather is not one, and sending a foot
        # with it would be rejected by validation.
        state = self.state()
        handle_command(state, Command.FOOT_LEFT, store)
        handle_command(state, Command.TAG_GATHER, store)

        assert store.events_for_clip(state.clip.clip_id)[0].foot is None

    def test_tagging_records_the_active_player(self, store):
        state = self.state()
        state.player_id = "23"
        handle_command(state, Command.TAG_GATHER, store)
        assert store.events_for_clip(state.clip.clip_id)[0].player_id == "23"

    def test_tagging_at_the_current_frame(self, store):
        state = self.state()
        state.goto(17)
        handle_command(state, Command.TAG_GATHER, store)
        assert store.events_for_clip(state.clip.clip_id)[0].frame == 17

    def test_a_rejected_tag_reports_rather_than_raising(self, store):
        # Pressing 's' before marking the gather is an ordinary mistake; the tool
        # should say so and keep going, not crash the session.
        state = self.state()
        state.goto(20)
        action = handle_command(state, Command.TAG_STEP, store)

        assert action is Action.CONTINUE
        assert state.message.startswith("rejected")
        assert len(store) == 0

    def test_a_warning_is_surfaced_but_the_event_is_kept(self, store):
        state = self.state()
        handle_command(state, Command.TAG_GATHER, store)
        handle_command(state, Command.FOOT_LEFT, store)
        for frame in (20, 25, 30):
            state.goto(frame)
            handle_command(state, Command.TAG_STEP, store)

        assert "WARNING" in state.message
        assert "traveling" in state.message
        assert len(store.events_for_clip(state.clip.clip_id)) == 4

    def test_undo_removes_the_last_tag(self, store):
        state = self.state()
        handle_command(state, Command.TAG_GATHER, store)
        state.goto(20)
        handle_command(state, Command.FOOT_LEFT, store)
        handle_command(state, Command.TAG_STEP, store)
        handle_command(state, Command.UNDO, store)

        remaining = store.events_for_clip(state.clip.clip_id)
        assert [e.event for e in remaining] == [EventType.GATHER]
        assert "undid step" in state.message

    def test_undo_with_nothing_to_undo_says_so(self, store):
        state = self.state()
        handle_command(state, Command.UNDO, store)
        assert "nothing to undo" in state.message

    def test_tagging_past_the_end_is_impossible_by_construction(self, store):
        # Navigation clamps, so the state machine cannot reach an invalid frame;
        # validation is the backstop for hand-edited files.
        state = self.state()
        handle_command(state, Command.LAST_FRAME, store)
        handle_command(state, Command.NEXT_JUMP, store)
        handle_command(state, Command.TAG_GATHER, store)

        assert store.events_for_clip(state.clip.clip_id)[0].frame == CLIP_FRAMES - 1

    def test_help_toggles(self, store):
        state = self.state()
        handle_command(state, Command.TOGGLE_HELP, store)
        assert state.show_help
        handle_command(state, Command.TOGGLE_HELP, store)
        assert not state.show_help


class TestFullLabellingSequence:
    def test_a_legal_two_step_sequence(self, store):
        """The shape of a normal labelling pass over one clip."""
        state = ClipReviewState(clip=make_clip())

        state.goto(12)
        handle_command(state, Command.TAG_GATHER, store)
        state.goto(18)
        handle_command(state, Command.FOOT_LEFT, store)
        handle_command(state, Command.TAG_STEP, store)
        state.goto(26)
        handle_command(state, Command.FOOT_RIGHT, store)
        handle_command(state, Command.TAG_STEP, store)
        handle_command(state, Command.TAG_PIVOT, store)

        events = sort_events(store.events_for_clip(state.clip.clip_id))
        assert [(e.event, e.frame) for e in events] == [
            (EventType.GATHER, 12),
            (EventType.STEP, 18),
            (EventType.PIVOT, 26),
            (EventType.STEP, 26),
        ]
        assert "WARNING" not in state.message
        assert steps_since_gather(events, player_id="1", upto_frame=26) == 2

    def test_two_players_in_one_clip_are_tracked_separately(self, store):
        state = ClipReviewState(clip=make_clip())

        handle_command(state, Command.TAG_GATHER, store)
        state.player_id = "2"
        state.goto(30)
        handle_command(state, Command.TAG_GATHER, store)
        state.goto(35)
        handle_command(state, Command.FOOT_LEFT, store)
        handle_command(state, Command.TAG_STEP, store)

        events = store.events_for_clip(state.clip.clip_id)
        assert steps_since_gather(events, player_id="1", upto_frame=59) == 0
        assert steps_since_gather(events, player_id="2", upto_frame=59) == 1


# --------------------------------------------------------------------------
# Frame buffer (needs ffmpeg to build the fixture video)
# --------------------------------------------------------------------------


@pytest.mark.ffmpeg
@requires_ffmpeg
class TestClipFrameBuffer:
    def test_loads_every_frame(self, synthetic_video):
        buffer = ClipFrameBuffer.load(synthetic_video)
        assert len(buffer) == SYNTHETIC_FRAME_COUNT

    def test_buffer_frame_n_is_source_frame_n(self, synthetic_video):
        """The labeller's frame index must name the picture they are looking at.

        This is Stage 1's frame-accuracy guarantee carried through to the point
        of use: an event recorded at frame N is only meaningful if frame N of the
        buffer is frame N of the clip. Decoding the marker bar proves it, where
        counting frames would not.
        """
        buffer = ClipFrameBuffer.load(synthetic_video)
        for index in (0, 1, 17, SYNTHETIC_FRAME_COUNT - 1):
            assert decode_frame_index(buffer.get(index)) == index

    def test_rejects_a_clip_that_disagrees_with_the_manifest(self, synthetic_video):
        # Every label is validated against the manifest's frame count, so a clip
        # that does not match it would let labels point at frames that are not
        # there. Refusing to label it is the only safe move.
        with pytest.raises(AnnotationRunError, match="manifest says"):
            ClipFrameBuffer.load(
                synthetic_video, expected_frames=SYNTHETIC_FRAME_COUNT + 5
            )

    def test_accepts_a_clip_that_matches_the_manifest(self, synthetic_video):
        buffer = ClipFrameBuffer.load(
            synthetic_video, expected_frames=SYNTHETIC_FRAME_COUNT
        )
        assert len(buffer) == SYNTHETIC_FRAME_COUNT

    def test_scales_down_for_display(self, synthetic_video):
        buffer = ClipFrameBuffer.load(synthetic_video, max_width=320)
        assert buffer.width == 320
        assert buffer.get(0).shape[1] == 320

    def test_leaves_smaller_frames_alone(self, synthetic_video):
        buffer = ClipFrameBuffer.load(synthetic_video, max_width=4096)
        assert buffer.width == 640

    def test_rejects_a_missing_file(self, tmp_path):
        with pytest.raises(AnnotationRunError, match="missing"):
            ClipFrameBuffer.load(tmp_path / "absent.mp4")

    def test_rejects_a_file_that_is_not_a_video(self, tmp_path):
        path = tmp_path / "not-a-video.mp4"
        path.write_text("this is not an mp4", encoding="utf-8")
        with pytest.raises(AnnotationRunError):
            ClipFrameBuffer.load(path)

    @pytest.mark.parametrize("index", [-1, SYNTHETIC_FRAME_COUNT])
    def test_rejects_an_out_of_range_frame(self, synthetic_video, index):
        buffer = ClipFrameBuffer.load(synthetic_video)
        with pytest.raises(IndexError):
            buffer.get(index)
