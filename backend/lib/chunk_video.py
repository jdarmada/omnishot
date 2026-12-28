"""
Scene-based video chunking.

Jina v5-omni samples 32 frames from any clip. Scene detection keeps each
indexed unit short enough that those frames actually cover the shot.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from scenedetect import AdaptiveDetector, detect

from .ingest_logging import format_duration, timestamp, window_description

CHUNKING_VERSION = "scene-windows-v2"
WINDOW_SEC = 3.0  # longest chunk handed to the embedding model
MAX_WINDOWS = 10  # most chunks one scene can produce
logger = logging.getLogger("omnishot")
# PySceneDetect's own "Detecting scenes..." line carries no clip name; we log ours.
logging.getLogger("pyscenedetect").setLevel(logging.WARNING)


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


@dataclass
class ChunkPlan:
    """Every chunk of a clip, decided but not necessarily written yet."""

    video_path: Path
    chunks: list[Chunk]

    def extract(self, chunk: Chunk) -> None:
        """Write the chunk's file unless a valid one is already there."""
        if not _has_video_stream(chunk.path):
            _ffmpeg_extract(self.video_path, chunk.path, chunk.start_sec, chunk.end_sec)


def plan_video(
    video_path: Path,
    out_dir: Path,
    min_scene_len_sec: float = 1.5,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> ChunkPlan:
    """Detect scenes and decide the windows of a clip; no chunk file is written.

    The total is known as soon as this returns, so a caller can embed the first chunks
    while the others are still being cut (``ChunkPlan.extract``).
    ``on_progress(stage, done, total)`` is told when scene detection starts.
    """
    notify = on_progress or (lambda stage, done, total: None)
    clip_id = video_path.stem
    clip_dir = prepare_clip_dir(video_path, out_dir)
    frame_rate = _frame_rate(video_path)

    try:
        total = _duration(video_path)
    except (subprocess.CalledProcessError, ValueError, OSError):
        total = None  # label only; the fallback below re-probes if it is needed
    label = f" [{format_duration(total)}]" if total is not None else ""
    prefix = f"{video_path.name}{label}"
    cache_file = clip_dir / ".scenes.json"
    ranges = _load_scenes(cache_file, min_scene_len_sec)
    from_cache = ranges is not None
    if ranges is None:
        notify("detecting scenes", 0, 0)
        logger.info("%s 🔍 Detecting scenes...", prefix)
        scenes = detect(
            str(video_path),
            AdaptiveDetector(
                adaptive_threshold=3.0,
                min_scene_len=int(min_scene_len_sec * 24),
            ),
        )
        ranges = [(s.get_seconds(), e.get_seconds()) for s, e in scenes]
        _save_scenes(cache_file, min_scene_len_sec, ranges)
    if not ranges:
        ranges = [(0.0, total if total is not None else _duration(video_path))]

    chunks: list[Chunk] = []
    for i, (start, end) in enumerate(ranges):
        windows = scene_windows(start, end)
        kept = []
        for j, (window_start, window_end) in enumerate(windows):
            # A fractional tail can end before the next source frame exists.
            first_frame = math.ceil(window_start * frame_rate - 1e-7)
            end_frame = math.ceil(window_end * frame_rate - 1e-7)
            if first_frame >= end_frame:
                continue
            kept.append((j, window_start, window_end, _position(j, len(windows))))
        scene_chunks = []
        for j, window_start, window_end, position in kept:
            chunk_id = f"{clip_id}__{i:03d}__{j:02d}"
            scene_chunks.append(
                Chunk(
                    clip_id=clip_id,
                    chunk_id=chunk_id,
                    path=clip_dir / f"{chunk_id}.mp4",
                    start_sec=window_start,
                    end_sec=window_end,
                    strategy=CHUNKING_VERSION,
                    scene_index=i,
                    scene_start_sec=start,
                    scene_end_sec=end,
                    position=position,
                )
            )
        if not scene_chunks:
            continue
        chunks.extend(scene_chunks)
        logger.debug(
            "%s · Shot %02d · %s → %s · duration %gs",
            video_path.name, i + 1, timestamp(start), timestamp(end), end - start,
        )
        for chunk in scene_chunks:
            logger.debug("%s · %s", video_path.name, window_description(chunk))
        logger.debug(
            "%s · Shot %02d · skipped: %gs",
            video_path.name, i + 1,
            max(0.0, end - start - sum(chunk.duration for chunk in scene_chunks)),
        )
    logger.info(
        "%s 🎞️  %d scenes %s → %d chunks to embed",
        prefix, len(ranges), "loaded from cache" if from_cache else "detected", len(chunks),
    )
    return ChunkPlan(video_path, chunks)


def chunk_video(
    video_path: Path,
    out_dir: Path,
    min_scene_len_sec: float = 1.5,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> list[Chunk]:
    """Write up to ``MAX_WINDOWS`` representative windows per scene to out_dir.

    ``on_progress(stage, done, total)`` is told when scene detection starts and after each
    chunk file is written.
    """
    notify = on_progress or (lambda stage, done, total: None)
    plan = plan_video(video_path, out_dir, min_scene_len_sec, on_progress)
    notify("extracting chunks", 0, len(plan.chunks))
    for n, chunk in enumerate(plan.chunks, start=1):
        plan.extract(chunk)
        notify("extracting chunks", n, len(plan.chunks))
    return plan.chunks


def scene_windows(start: float, end: float) -> list[tuple[float, float]]:
    """Return chronological, nonoverlapping windows covering a scene's key moments.

    A scene of at most ``WINDOW_SEC`` is kept whole. A longer one yields
    ``min(MAX_WINDOWS, max(2, floor(duration / WINDOW_SEC)))`` windows of
    ``min(WINDOW_SEC, duration / n)`` seconds, spread evenly from the first to the
    last instant; the gaps between them are skipped.
    """
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return []
    duration = end - start
    if duration <= WINDOW_SEC:
        return [(start, end)]
    n = min(MAX_WINDOWS, max(2, math.floor(duration / WINDOW_SEC)))
    size = min(WINDOW_SEC, duration / n)
    step = (duration - size) / (n - 1)
    windows = [(start + k * step, start + k * step + size) for k in range(n)]
    windows[-1] = (end - size, end)  # no float drift on the last window
    return windows


def _position(index: int, count: int) -> str:
    """Label of window ``index`` among ``count`` windows of one scene."""
    if count == 1:
        return "full"
    if index == 0:
        return "start"
    return "end" if index == count - 1 else "middle"


def _load_scenes(path: Path, min_scene_len_sec: float) -> list[tuple[float, float]] | None:
    """Scene ranges saved by a previous run on the same source, if any."""
    try:
        data = json.loads(path.read_text())
        if data["min_scene_len_sec"] != min_scene_len_sec:
            return None
        return [(float(a), float(b)) for a, b in data["ranges"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_scenes(path: Path, min_scene_len_sec: float, ranges: list[tuple[float, float]]) -> None:
    path.write_text(json.dumps({"min_scene_len_sec": min_scene_len_sec, "ranges": ranges}))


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


def _source_key(path: Path) -> str:
    """Identity of the source file's content, as far as size and mtime tell."""
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


class ClipNameCollision(RuntimeError):
    """Two different library files would share one chunk folder (same file name)."""


def prepare_clip_dir(video_path: Path, out_dir: Path) -> Path:
    """Return ``out_dir/<clip name>``, emptied if it holds chunks of another source.

    Chunk ids carry no version or fingerprint, so the folder's ``.source.json`` is
    what tells stale chunks and embeddings from valid ones: when the source file
    changed (size/mtime) or the chunking version moved on, everything in the folder
    is dropped and rebuilt. A folder without that file (embeddings restored from
    Elasticsearch) is adopted as is.
    """
    clip_dir = out_dir / video_path.stem
    clip_dir.mkdir(parents=True, exist_ok=True)
    meta_file = clip_dir / ".source.json"
    wanted = {"key": _source_key(video_path), "chunking_version": CHUNKING_VERSION}
    try:
        saved = json.loads(meta_file.read_text())
    except (OSError, ValueError):
        saved = None
    if saved is not None and {k: saved.get(k) for k in wanted} != wanted:
        other = Path(saved.get("source", ""))
        if other != video_path and other.is_file():
            raise ClipNameCollision(
                f"{video_path} and {other} share the name {video_path.stem!r}; rename one of them"
            )
        logger.info("%s: source or chunking changed, dropping its old chunks", video_path.name)
        shutil.rmtree(clip_dir)
        clip_dir.mkdir(parents=True)
    tmp = meta_file.with_name(".source.json.tmp")
    tmp.write_text(json.dumps({**wanted, "source": str(video_path)}))
    os.replace(tmp, meta_file)
    return clip_dir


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


def _has_video_stream(path: Path) -> bool:
    """True when ``path`` is a readable file holding a video stream.

    Guards the reuse of chunk files left by an interrupted run (a stopped backend
    can leave an mp4 header with no stream, which no later retry would repair).
    """
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout
    except (subprocess.CalledProcessError, OSError):
        return False
    return "video" in out


def _ffmpeg_extract(src: Path, dst: Path, start: float, end: float) -> None:
    """Cut ``[start, end]`` of ``src`` into ``dst``, atomically.

    ffmpeg writes a sibling temp file that is renamed on success, so ``dst`` is
    either complete or absent, never a partial file.
    """
    tmp = dst.with_name(f".{dst.stem}.part{dst.suffix}")
    try:
        _run_ffmpeg_extract(src, tmp, start, end)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _run_ffmpeg_extract(src: Path, dst: Path, start: float, end: float) -> None:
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
