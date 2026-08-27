# Reproducible environment for the SmartReferee pipeline.
#
# The image exists mostly to pin ffmpeg alongside the Python dependencies. The
# frame-accuracy guarantees in smartref.video depend on ffmpeg's seek behaviour,
# so "which ffmpeg" is as much a part of the environment as "which numpy".
#
# CPU only. Pose extraction with GPU acceleration is a later stage and will need
# a CUDA base image; ingestion is ffmpeg-bound and gains nothing from one.
#
#   docker build -t smartreferee .
#   docker run --rm -v "$PWD/data:/app/data" smartreferee \
#       split -i data/raw/game.mp4 -o data/clips --dry-run

FROM python:3.12-slim-bookworm

# ffmpeg brings in ffprobe, which the pipeline needs for probing and for the
# post-cut frame count verification.
#
# libgl1 and libglib2.0-0 are for OpenCV. PySceneDetect requires the GUI-enabled
# `opencv-python` wheel by name, so the headless build cannot be substituted (see
# pyproject.toml), and that wheel links against these at import time even when
# nothing ever opens a window.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, so edits to source do not invalidate the dependency layer.
COPY requirements.lock.txt ./
RUN pip install --no-cache-dir -r requirements.lock.txt

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps -e .

# Run as a non-root user, and give it ownership of the data directory so clips
# written to a mounted volume are not left owned by root on the host.
RUN useradd --create-home --uid 1000 referee \
    && mkdir -p /app/data \
    && chown -R referee:referee /app
USER referee

ENTRYPOINT ["smartref"]
CMD ["--help"]
