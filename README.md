# SmartReferee

Detecting **traveling violations** in basketball footage, grounded in the actual
NBA rule rather than a "player moved too far without dribbling" heuristic.

The goal is a system that takes a short clip and returns a call — travel or
legal — by reconstructing the thing the rule is actually about: when the player
gathered the ball, and how many steps they took after that.

---

## Status

Built as a sequence of stages, each consuming the previous stage's manifest.

| Stage | What it does | State |
|---|---|---|
| **1. Ingestion** | Source video → play-level clips + manifest | **Implemented** |
| 2. Annotation | Clips → gather/step/pivot event labels | Next |
| 3. Pose extraction | Clips → per-frame keypoints per tracked player | Planned |
| 4. Features | Keypoints → foot-contact and gather features | Planned |
| 5a. Rule baseline | Features → step count → call, straight from the rule | Planned |
| 5b. Temporal model | Keypoint sequence → call (TCN/LSTM), compared to 5a | Planned |
| 6. Demo | Gradio upload → annotated video with call + confidence | Planned |

Only stage 1 exists today. It is documented here in full; the rest is roadmap.

---

## The rule

NBA Rulebook, Section XIII — Traveling. The parts the detector has to model:

- A player who **gathers** the ball while moving may take **two steps** to stop,
  pass, or shoot.
- **Step one** is when a foot (or both feet) touches the floor after gaining
  control. **Step two** is when the other foot touches down after that.
- Landing on one foot first restricts pivoting to that foot; landing on both
  simultaneously allows either.
- Once the pivot foot leaves the floor, the ball must be released before it
  returns.
- After a gather, touching the floor twice consecutively with the same foot (a
  "hop") is a violation.

Two things follow, and they shape the whole design:

1. **The gather is the clock start.** Everything is counted relative to it, and
   the gather is the single hardest event to identify — it is a hand/ball
   relationship, not a body pose, and it is frequently occluded by the player's
   own body on a drive.
2. **A step is a foot-floor contact event, not displacement.** So the pipeline
   needs per-frame foot positions precise enough to detect touchdowns, which is
   what drives the frame-accuracy requirements below.

---

## Stage 1: Ingestion

Cuts a long recording into play-level clips and records exactly where each one
came from.

### Install

Needs Python 3.10+ and `ffmpeg`/`ffprobe` on PATH.

```bash
# Ubuntu/Debian: sudo apt install ffmpeg
# macOS:         brew install ffmpeg
# Windows:       winget install Gyan.FFmpeg

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Check your footage first

```bash
smartref probe data/raw/game.mp4
```

```
resolution    : 1920x1080
frame rate    : 29.97003 fps (exactly 30000/1001)
frames        : 41250 (from metadata)
```

Run this on anything new, especially self-filmed footage. If it warns about a
variable frame rate, re-encode to constant frame rate before labelling — see
[Frame rates are rational](#frame-rates-are-rational-not-floats).

### The workflow

Shot detection alone will not give you plays. **A shot boundary is not a play
boundary**: broadcast cuts to replays, the bench and the crowd, so one play spans
several shots, while a whole possession — gather, steps, whistle — usually sits
*inside* one continuous shot with no cut near the moment of interest.

So the detector is used to bootstrap a sheet you then correct by hand. Correcting
a rough boundary is far quicker than finding one from a blank file.

**1. Detect rough boundaries and export them.** Nothing is cut.

```bash
smartref split -i data/raw/game.mp4 --dry-run \
    --export-segments data/segments.csv
```

**2. Correct the sheet.** Fix boundaries, delete cutaways, mark provisional
labels:

```csv
start,end,start_frame,end_frame,duration_s,label,note
00:00:12.512,00:00:15.148,375,454,2.636,travel,euro step, clear
00:00:31.031,00:00:34.234,930,1026,3.203,legal,
```

Edit the **timecodes** or the **frame indices** — both work. The frame columns are
exact and win by default, but if you change a timecode so it no longer matches,
your edit is detected and used instead. Adding a row by hand means leaving the
frame columns blank.

**3. Cut the clips.**

```bash
smartref split -i data/raw/game.mp4 -o data/clips \
    --strategy timestamps --segments data/segments.csv \
    --pad-pre 0.5 --pad-post 0.5
```

You get one `.mp4` per play plus a `manifest.json`.

### Useful options

| Flag | Why |
|---|---|
| `--pad-pre/--pad-post SECONDS` | Handles around each segment; the pre-handle recovers a gather that happened before your marked start. |
| `--min-clip-seconds` | Drops graphics stings and cutaways from the detector's output. |
| `--adaptive` | Scores against a rolling window instead of a fixed threshold; more robust to arena lighting and fast camera pans. |
| `--threshold` | Detector sensitivity. Broadcast basketball often wants *higher* than the 27 default, since bright fast pans read as cuts. |

---

## Design decisions

The choices worth explaining, because each one prevents a specific silent
failure.

### Clips are re-encoded, never stream-copied

The fast way to cut a clip is `ffmpeg -c copy`, which never decodes. But a stream
copy can only start on a keyframe, so ffmpeg silently moves the start back to the
nearest one — potentially seconds earlier on long-GOP broadcast footage.

The clip still plays perfectly, which is what makes this dangerous. Every
annotated frame index in it would be offset by an unknown amount, and nothing
would look wrong until the step counter started disagreeing with the labels for
no visible reason.

So clips are re-encoded at CRF 18 (near-lossless — generation loss lands hardest
on the small, fast details pose estimation depends on, like a foot at the instant
it touches the floor). It costs seconds per clip and buys a clip whose frame 0 is
exactly the frame requested.

**Every cut is then verified** by counting the frames that actually came out. A
mismatch is an error, not a warning nobody reads.

### Frame rates are rational, not floats

Broadcast footage is 29.97 fps, which is really **30000/1001**. Treating it as
30.0 drifts about one frame per 33 seconds. Since step one and step two might be
eight frames apart, a silent one-frame drift between a label and the pose row it
points at is a correctness bug, not a rounding detail.

Frame rates are carried as `fractions.Fraction` end to end, stored in the manifest
as `"30000/1001"`, and only collapse to float at the ffmpeg command line.

This also means **variable-frame-rate sources are rejected loudly** rather than
quietly mis-indexed — the mapping from timestamp to frame is no longer a single
multiplication. Phone footage is the usual culprit, which matters for the planned
self-filmed dataset.

### The manifest is the contract

Downstream stages read `manifest.json`, never a directory listing. It records the
source path and **SHA-256**, the exact frame range each clip came from, the frame
rate as a rational, and the settings that produced the run.

That buys three things: labels can't be silently invalidated by a re-downloaded
source; clip sets are reproducible; and clips can be **grouped by source hash when
splitting train/test**, so two clips from the same possession cannot land on
opposite sides of the split and leak.

Clip IDs (`game_000375_000454`) are deterministic, so re-running ingestion
reproduces identical IDs and a partly finished annotation pass survives instead of
being orphaned.

### Padding does not create overlap

Padding that would make two clips collide is cut back to the midpoint of their
original gap. Overlapping clips duplicate frames, and duplicated frames across a
train/test split are leakage. (A consequence: segments that already touch have no
gap to share, so padding between them is a no-op. That is why padding mostly
matters for the timestamp strategy.)

### Audio is kept

Useless for pose estimation, but a referee's whistle is a strong cue for a human
trying to find the moment of the call.

---

## Development

```bash
pytest                    # full suite
pytest -m "not ffmpeg"    # pure logic only, no ffmpeg needed
ruff check src tests
ruff format src tests
```

**249 tests.** The pure logic — frame arithmetic, interval shaping, manifest
round-trips, CSV reconciliation — has no third-party imports and runs anywhere.
Integration tests are marked `ffmpeg` and shell out to the real binaries.

The suite is built around one central test. Verifying a cut is *frame-accurate*
needs more than counting frames, since a cut offset by ten frames still produces
the right count. So `tests/conftest.py` renders a synthetic video at 30000/1001
fps in which **every frame encodes its own index** as the position of a marker
bar. Tests then cut a clip, decode it, and assert it contains exactly the source
frames requested.

That test earned its place immediately: it caught an off-by-one where every clip
started one frame late, because `ffmpeg -ss` keeps frames with `pts >= target`,
so seeking to the midpoint of the wanted frame discards that very frame. A
frame-count check would have passed. See `seek_seconds_for_frame` in
`src/smartref/timing.py`.

CI runs lint, format, and the full suite on Python 3.10 and 3.12 with ffmpeg
installed, plus a separate job without ffmpeg to prove the pure logic stays
independent of it.

### Docker

```bash
docker build -t smartreferee .
docker run --rm -v "$PWD/data:/app/data" smartreferee \
    split -i data/raw/game.mp4 -o data/clips --dry-run
```

Pins ffmpeg alongside the Python dependencies — the frame-accuracy guarantees
depend on ffmpeg's seek behaviour, so "which ffmpeg" is as much part of the
environment as "which numpy".

### Layout

```
src/smartref/
├── timing.py       # frame <-> time arithmetic          (pure)
├── segments.py     # frame intervals and their shaping  (pure)
├── manifest.py     # the ingestion output contract      (pure)
├── video.py        # ffmpeg/ffprobe adapter
├── strategies.py   # shot detection, timestamp sheets
├── splitter.py     # orchestration
└── cli.py          # command line
```

The pure modules hold the logic worth testing exhaustively; I/O is confined to
`video.py` so the rest of the package deals in dataclasses.

---

## Hardware

Designed for offline batch processing of short clips on a single workstation
(Ryzen 7 5800X / RTX 3060 Ti / 16 GB), not real-time full-game analysis.
Ingestion is ffmpeg-bound and CPU-only; the GPU matters from stage 3 onward.

## Data

No footage is committed. `data/` holds manifests and annotation CSVs — the work —
while the pixels are regenerated from a source plus its manifest. See
[`data/README.md`](data/README.md).

## License

MIT. Applies to the code only; footage used during development is not
redistributed and carries its own rights.
