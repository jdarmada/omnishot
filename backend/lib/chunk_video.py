"""
Scene-based video chunking.

Jina v5-omni samples 32 frames from any clip. Scene detection keeps each
indexed unit short enough that those frames actually cover the shot.
"""

from __future__ import annotations

import hashlib
import logging
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from scenedetect import AdaptiveDetector, detect

from .ingest_logging import timestamp, window_description

CHUNKING_VERSION = "scene-windows-v1"
logger = logging.getLogger("omnishot")


@dataclass
class Chunk:
    clip_id: str
    chunk_id: str
    path: Path
    start_sec: float
    end_sec: float
    strategy: str = CHUNKING_VERSION
    scene_index: int = 0
    scene_start_sec: float | None = None
    scene_end_sec: float | None = None
    position: str = "full"

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec


def chunk_video(
    video_path: Path,
    out_dir: Path,
    min_scene_len_sec: float = 1.5,
) -> list[Chunk]:
    """Write up to three representative windows per scene to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_id = video_path.stem
    fingerprint = _source_fingerprint(video_path)
    frame_rate = _frame_rate(video_path)

    scenes = detect(
        str(video_path),
        AdaptiveDetector(
            adaptive_threshold=3.0,
            min_scene_len=int(min_scene_len_sec * 24),
        ),
    )
    ranges = [(s.get_seconds(), e.get_seconds()) for s, e in scenes]
    if not ranges:
        ranges = [(0.0, _duration(video_path))]

    chunks: list[Chunk] = []
    for i, (start, end) in enumerate(ranges):
        windows = scene_windows(start, end)
        if not windows:
            continue
        positions = {
            1: ("full",),
            2: ("start", "end"),
            3: ("start", "middle", "end"),
        }[len(windows)]
        scene_chunks: list[Chunk] = []
        for j, (window_start, window_end) in enumerate(windows):
            # A fractional tail can end before the next source frame exists.
            first_frame = math.ceil(window_start * frame_rate - 1e-7)
            end_frame = math.ceil(window_end * frame_rate - 1e-7)
            if first_frame >= end_frame:
                continue
            chunk_id = f"{clip_id}__{CHUNKING_VERSION}__{fingerprint}__{i:03d}__{j:02d}"
            chunk_path = out_dir / f"{chunk_id}.mp4"
            _ffmpeg_extract(video_path, chunk_path, window_start, window_end)
            scene_chunks.append(
                Chunk(
                    clip_id=clip_id,
                    chunk_id=chunk_id,
                    path=chunk_path,
                    start_sec=window_start,
                    end_sec=window_end,
                    strategy=CHUNKING_VERSION,
                    scene_index=i,
                    scene_start_sec=start,
                    scene_end_sec=end,
                    position=positions[j],
                )
            )
        chunks.extend(scene_chunks)
        logger.info(
            "%s · Shot %02d · %s → %s · duration %gs",
            video_path.name, i + 1, timestamp(start), timestamp(end), end - start,
        )
        for chunk in scene_chunks:
            logger.info("%s · %s", video_path.name, window_description(chunk))
        logger.info(
            "%s · Shot %02d · skipped: %gs",
            video_path.name, i + 1,
            max(0.0, end - start - sum(chunk.duration for chunk in scene_chunks)),
        )
    return chunks


def scene_windows(start: float, end: float) -> list[tuple[float, float]]:
    """Return chronological, nonoverlapping scene windows of at most 3 seconds."""
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return []
    duration = end - start
    if duration <= 3:
        return [(start, end)]
    if duration <= 6:
        return [(start, start + 3), (start + 3, end)]
    if duration <= 9:
        return [(start, start + 3), (start + 3, end - 3), (end - 3, end)]
    middle_start = start + (duration - 3) / 2
    return [(start, start + 3), (middle_start, middle_start + 3), (end - 3, end)]


def _duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(out.strip())


def _source_fingerprint(path: Path) -> str:
    stat = path.stat()
    return hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:12]


def _frame_rate(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=avg_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ]
    )
    rate = float(Fraction(out.decode().strip()))
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Invalid video frame rate: {rate}")
    return rate


def _ffmpeg_extract(src: Path, dst: Path, start: float, end: float) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-ss",
            str(start),
            "-t",
            str(end - start),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
    )
