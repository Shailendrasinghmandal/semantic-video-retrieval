"""Sequential sampling from video presentation timestamps."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from PIL import Image

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


@dataclass(frozen=True)
class Sample:
    video_id: str
    time_s: float
    image: Image.Image


def list_videos(directory: Path) -> list[Path]:
    paths = sorted(p for p in directory.iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if not paths:
        raise ValueError(f"No supported videos found in {directory}")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Video filename stems must be unique IDs")
    return paths


def timed_frames(path: Path):
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = container.streams.video[0]
        # MP4 timestamps are relative to the clip, not original dataset time.
        if container.start_time is not None:
            start = float(container.start_time) / av.time_base
        elif stream.start_time is not None and stream.time_base is not None:
            start = float(stream.start_time * stream.time_base)
        else:
            start = None
        last_time = -1.0
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Missing presentation timestamp in {path}")
            pts = float(frame.pts * frame.time_base)
            if start is None:
                start = pts
            time_s = pts - start
            if time_s < -1e-6:
                continue
            time_s = max(0.0, time_s)
            if time_s + 1e-6 < last_time:
                raise ValueError(f"Nonmonotonic presentation timestamps in {path}")
            last_time = time_s
            yield time_s, frame


def sample_video(path: Path, fps: float) -> Iterator[Sample]:
    if fps <= 0:
        raise ValueError("sample FPS must be positive")
    next_tick = 0
    for time_s, frame in timed_frames(path):
        if time_s + 1e-6 >= next_tick / fps:
            # Keep the actual frame PTS; do not invent a timestamp or duplicate
            # frames when input fps is lower than the requested sample rate.
            yield Sample(path.stem, time_s, frame.to_image())
            next_tick = int((time_s + 1e-6) * fps) + 1


def nearest_frames(path: Path, targets: list[float]) -> dict[float, Image.Image]:
    """Get frames nearest to requested timestamps in one sequential decode."""
    pending = sorted(set(targets))
    found = {}
    previous = None
    i = 0
    for time_s, frame in timed_frames(path):
        while i < len(pending) and pending[i] <= time_s + 1e-8:
            target = pending[i]
            chosen = frame
            if previous is not None and abs(previous[0] - target) < abs(time_s - target):
                chosen = previous[1]
            found[target] = chosen.to_image()
            i += 1
        if i == len(pending):
            return found
        previous = (time_s, frame)
    if previous:
        while i < len(pending):
            found[pending[i]] = previous[1].to_image()
            i += 1
    if len(found) != len(pending):
        raise ValueError(f"Unable to recover evidence frames from {path}")
    return found
