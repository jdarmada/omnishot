"""Shared human-readable descriptions of emitted video windows."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def timestamp(seconds: float) -> str:
    """Format rounded milliseconds, adding an hour component when needed."""
    total_milliseconds = round(seconds * 1000)
    total_seconds, milliseconds = divmod(total_milliseconds, 1000)
    total_minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(total_minutes, 60)
    prefix = f"{hours:02d}:" if hours else ""
    return f"{prefix}{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def format_duration(seconds: float) -> str:
    """Compact human duration: ``850ms``, ``4.2s``, ``2m15s`` or ``1h02m03s``."""
    if seconds < 1:
        return f"{round(seconds * 1000)}ms"
    if seconds < 10:
        return f"{seconds:.1f}s"
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def window_description(chunk: Any) -> str:
    """Describe an emitted window using its original shot and planned position."""
    shot = getattr(chunk, "scene_index", 0) + 1
    position = getattr(chunk, "position", "full")
    duration = chunk.end_sec - chunk.start_sec
    return (
        f"Shot {shot:02d} · {position} · "
        f"{timestamp(chunk.start_sec)} → {timestamp(chunk.end_sec)} · {duration:g}s"
    )


def window_summary(chunks: Iterable[Any]) -> str:
    """Summarize actual emitted windows and their combined indexed duration."""
    chunks = list(chunks)
    shots = {getattr(chunk, "scene_index", 0) for chunk in chunks}
    counts = {position: 0 for position in ("full", "start", "middle", "end")}
    duration = 0.0
    for chunk in chunks:
        position = getattr(chunk, "position", "full")
        if position in counts:
            counts[position] += 1
        duration += chunk.end_sec - chunk.start_sec
    return (
        f"{len(shots)} shots · {len(chunks)} windows · "
        + " · ".join(f"{position}: {count}" for position, count in counts.items())
        + f" · indexed: {duration:g}s"
    )
