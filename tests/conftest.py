"""Shared fixtures, including a synthetic video that identifies its own frames.

Verifying that a cut is *frame-accurate* needs more than counting the output's
frames: a cut that is offset by ten frames still produces the right count. So the
fixture here renders a video in which every frame is visually distinguishable --
a white bar whose horizontal position is a function of the frame index -- letting
a test decode a clip and recover which source frames it actually contains.

The video is rendered at 30000/1001 fps on purpose. An off-by-one from
fractional-rate arithmetic is exactly the failure this is guarding against, and
it cannot happen at an integer rate.
"""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

NTSC = Fraction(30000, 1001)

#: Frames in the synthetic source. Enough to cut several distinct clips from.
SYNTHETIC_FRAME_COUNT = 60
SYNTHETIC_WIDTH = 640
SYNTHETIC_HEIGHT = 360

#: The marker bar for frame ``i`` spans x in ``[BAR_X0 + i*BAR_STEP, ... + BAR_WIDTH)``.
BAR_X0 = 5
BAR_STEP = 10
BAR_WIDTH = 20
BAR_Y0, BAR_Y1 = 100, 260


def ffmpeg_available() -> bool:
    """Whether both ffmpeg and ffprobe are on PATH."""
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


requires_ffmpeg = pytest.mark.skipif(
    not ffmpeg_available(), reason="needs ffmpeg and ffprobe on PATH"
)


def render_marker_frame(index: int) -> np.ndarray:
    """Render one frame of the synthetic video, encoding ``index`` in bar position."""
    frame = np.zeros((SYNTHETIC_HEIGHT, SYNTHETIC_WIDTH, 3), dtype=np.uint8)
    x0 = BAR_X0 + index * BAR_STEP
    frame[BAR_Y0:BAR_Y1, x0 : x0 + BAR_WIDTH] = 255
    return frame


def decode_frame_index(frame: np.ndarray) -> int:
    """Recover the source frame index a decoded frame came from.

    Uses the bar's centroid rather than an exact pixel match, so lossy encoding
    softening the bar's edges cannot change the answer.

    Raises:
        AssertionError: if no marker bar is visible, which would mean the frame
            is not from the synthetic video at all.
    """
    grey = frame.mean(axis=2)
    column_means = grey.mean(axis=0)
    peak = column_means.max()
    assert peak > 20, "no marker bar found; is this a frame of the synthetic video?"

    bright = np.where(column_means > peak * 0.5)[0]
    centre = float(bright.mean())
    bar_centre_at_zero = BAR_X0 + BAR_WIDTH / 2
    return int(round((centre - bar_centre_at_zero) / BAR_STEP))


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory) -> Path:
    """Render the marker video once per test session and return its path."""
    if not ffmpeg_available():
        pytest.skip("needs ffmpeg and ffprobe on PATH")

    import cv2

    root = tmp_path_factory.mktemp("synthetic")
    frame_dir = root / "frames"
    frame_dir.mkdir()

    for index in range(SYNTHETIC_FRAME_COUNT):
        cv2.imwrite(str(frame_dir / f"{index:05d}.png"), render_marker_frame(index))

    video_path = root / "synthetic.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            f"{NTSC.numerator}/{NTSC.denominator}",
            "-start_number",
            "0",
            "-i",
            str(frame_dir / "%05d.png"),
            "-c:v",
            "libx264",
            # Near-lossless: the test asserts on frame identity, and the encoder
            # should not be the thing that makes that ambiguous.
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        check=True,
        capture_output=True,
    )
    return video_path


@pytest.fixture
def read_clip_frames():
    """Return a helper that decodes a clip into a list of source frame indices."""

    def _read(path: Path) -> list[int]:
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            indices = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                indices.append(decode_frame_index(frame))
            return indices
        finally:
            capture.release()

    return _read
