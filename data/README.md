# Data directory

Video files are **not committed**. Source footage carries its own rights, and
clips are reproducible from a source plus a manifest, so the repository tracks
the work (manifests, segment sheets, annotations) and regenerates the pixels.

`.gitignore` is set up to match: media files are excluded, while `manifest.json`,
`*.csv` and `*.md` under `data/` are kept.

## Layout

```
data/
├── raw/            # source recordings, as downloaded or filmed  (ignored)
│   └── game.mp4
├── segments.csv    # hand-corrected clip boundaries              (committed)
├── clips/
│   ├── manifest.json                    # ingestion output       (committed)
│   ├── game_000375_000454.mp4           # one clip per play      (ignored)
│   └── ...
└── annotations/
    └── events.csv  # gather/step/pivot labels, stage 2           (committed)
```

## The annotation file

`data/annotations/events.csv` is the labelling work itself and the most valuable
thing in the repository — clips can be re-cut from a source in minutes, but the
labels represent a human watching footage frame by frame.

It is written incrementally: every event is flushed to disk as it is made, so an
interrupted session loses nothing. Its `frame` column is an index **within the
clip**, which only means anything alongside the manifest that produced that clip.
Committing the two together is what keeps the labels interpretable.

```bash
smartref annotate --list    # what is labelled so far
```

## Reproducing the clips

Given `data/raw/game.mp4` and a committed `data/segments.csv`:

```bash
smartref split -i data/raw/game.mp4 -o data/clips \
    --strategy timestamps --segments data/segments.csv
```

The manifest records the source file's SHA-256. If the hash of your `game.mp4`
does not match the one in a committed manifest, you have a different encode, and
the frame indices in the annotations will not refer to the frames you think they
do. Check it before trusting a set of labels against fresh footage:

```bash
sha256sum data/raw/game.mp4
```

## A note on sources

Broadcast footage is fine for development but awkward to redistribute. The plan
is to supplement it with self-filmed pickup and rec-league footage, which is
cleaner both legally and technically — a fixed camera at a known angle avoids the
cuts, zooms and occlusions that make broadcast video hard.

Before labelling any self-filmed clip, run:

```bash
smartref probe data/raw/your-clip.mp4
```

Phones often record at a variable frame rate, which breaks the assumption that a
timestamp maps to a frame index by multiplication. The command warns when it sees
one and prints the `ffmpeg` invocation to convert to constant frame rate.
