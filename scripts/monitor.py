#!/usr/bin/env python3
"""Terminal monitor: backend log lines scroll above a live progress panel.

The panel shows, for the clip being embedded, a progress bar for the whole video,
one for the current scene, and a map of every scene split into chunks. It polls
``GET /api/progress``; without a terminal it simply follows the log.

    python scripts/monitor.py --log .logs/backend.log --url http://127.0.0.1:8001 --level WARNING
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

# State character → (cell glyph, rich style). See backend/lib/progress.py.
CELLS = {
    "#": ("█", "green"),
    "c": ("█", "cyan"),
    "~": ("█", "bold yellow blink"),
    "x": ("█", "bold red"),
    ".": ("░", "grey50"),
}
LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}
# "2026-12-28 17:07:42,859 INFO    …" (app) or "INFO:     …" (uvicorn)
LEVEL_RE = re.compile(r"^(?:\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ |)(DEBUG|INFO|WARNING|ERROR|CRITICAL)\b")
LEVEL_STYLE = {"WARNING": "yellow", "ERROR": "bold red", "CRITICAL": "bold red", "DEBUG": "dim"}


def fmt_seconds(seconds: float) -> str:
    total = int(seconds)
    minutes, secs = divmod(total, 60)
    return f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"


def bar(done: int, total: int, width: int, style: str = "green") -> Text:
    """``███░░░`` bar, ``done`` of ``total`` filled."""
    filled = round(width * done / total) if total else 0
    text = Text()
    text.append("█" * filled, style=style)
    text.append("░" * (width - filled), style="grey50")
    return text


def chunk_map(scenes: list[str]) -> Text:
    """One ``▕███▏`` group per scene, one cell per chunk; groups wrap, never split."""
    text = Text()
    for k, row in enumerate(scenes):
        if k:
            text.append(" ")
        text.append("▕", style="grey50")
        for state in row:
            glyph, style = CELLS.get(state, CELLS["."])
            text.append(glyph, style=style)
        text.append("▏", style="grey50")
    return text


def current_scene(scenes: list[str]) -> int | None:
    """Scene being embedded, else the last scene that has progressed, else None."""
    for k, row in enumerate(scenes):
        if "~" in row:
            return k
    for k in range(len(scenes) - 1, -1, -1):
        if set(scenes[k]) - {"."}:
            return k
    return None


MAX_LIBRARY_STEPS = 80

# Thread state → (glyph, style): the glyph carries the meaning when colours are off.
STATE_STYLE = {
    "busy": ("▶", "green"),
    "wait": ("⏸", "yellow"),
    "idle": ("💤", "grey50"),
    "error": ("❌", "bold red"),
}


def fmt_elapsed(seconds: float) -> str:
    return f"{seconds:.1f}s" if seconds < 10 else fmt_seconds(seconds)


def pool_lines(pool: dict, width: int, peak: int = 0) -> list[Text]:
    """A pool header (threads busy, queue, rate) followed by one line per thread."""
    busy, size, queue = pool["busy"], pool["size"], pool["queue"]
    threads = pool["threads"]
    head = Text(f"{pool['label']:<9}", style="bold")
    head.append("▕", style="grey50")
    head.append("█" * busy, style="green")
    head.append("░" * (size - busy), style="grey50")
    head.append("▏", style="grey50")
    head.append(f" {busy}/{size}   queue ", style="")
    head.append_text(bar(queue, max(peak, queue, 1), 10 if width >= 80 else 5, "cyan"))
    head.append(f" {queue} {pool['unit']}")
    rate = pool["rate_per_min"]
    if width >= 70:  # the rate is the first thing to go on a narrow terminal
        per_second = pool["unit"] in ("chunks", "docs")
        head.append(
            f" · {rate / 60:.1f} {pool['unit']}/s" if per_second else f" · {rate:.1f} {pool['unit']}/min",
            style="dim",
        )
    if any(t["state"] in ("wait", "error") for t in threads):
        head.append(" ⚠️", style="yellow")
    lines = [head]
    name_w = max((len(t["name"]) for t in threads), default=0)
    for t in threads:
        glyph, style = STATE_STYLE.get(t["state"], STATE_STYLE["idle"])
        line = Text(f"  {t['name']:<{name_w}} ")
        line.append(glyph + " ", style=style)
        if t["state"] == "idle":
            detail = f"last: {t['last']}  {fmt_seconds(t['last_ago'])} ago" if t["last"] else "idle"
            right = ""
        else:
            detail, right = t["task"], fmt_elapsed(t["elapsed"])
        room = max(10, width - len(line.plain) - len(right) - 3)
        detail_text = Text(detail, style="dim" if t["state"] == "idle" else style if t["state"] != "busy" else "")
        detail_text.truncate(room, overflow="ellipsis", pad=True)
        line.append_text(detail_text)
        line.append(f" {right}", style="dim")
        lines.append(line)
    return lines


def library_line(library: dict | None, width: int) -> Text | None:
    """``Library ███░░░ 12/86 14%``: one step per video, at most ``MAX_LIBRARY_STEPS`` wide."""
    if not library or not library.get("total"):
        return None
    total, done = library["total"], library["done"]
    label = "Library "
    suffix = f"  {done}/{total}  {100 * done / total:.0f}%"
    steps = max(1, min(MAX_LIBRARY_STEPS, total, width - len(label) - len(suffix)))
    line = Text(label)
    line.append_text(bar(done, total, steps, "magenta"))
    line.append(suffix)
    return line


def render_panel(snap: dict | None, width: int = 80, peaks: dict | None = None) -> Group:
    """Build the live panel from a ``/api/progress`` snapshot (None = backend offline).

    ``peaks`` maps a pool id to the longest queue seen since it was last empty, which
    gives the queue bars their scale.
    """
    pools = (snap or {}).get("pools") or []
    group = _clip_panel(snap, show_next=not pools)
    parts: list = []
    library = library_line(snap.get("library") if snap else None, width)
    if library is not None:
        parts += [library, Text("")]
    for pool in pools:
        parts += pool_lines(pool, width, (peaks or {}).get(pool["id"], 0))
        parts.append(Text(""))
    return Group(*parts, *group.renderables) if parts else group


def _clip_panel(snap: dict | None, show_next: bool = True) -> Group:
    if snap is None:
        return Group(Text("⚠️  backend offline", style="yellow"))
    clip, phase = snap.get("clip"), snap.get("phase")
    if not clip:
        return Group(Text("💤 watching the library", style="dim"))
    head = Text(f"{clip}", style="bold")
    if snap.get("video_len"):
        head.append(f" [{snap['video_len']}]", style="dim")
    waiting = [
        Text(f"Next   {'✂️  chunking' if n['phase'] == 'chunking' else '⏳ embedding'} {n['clip']}", style="dim")
        for n in (snap.get("next", []) if show_next else [])
    ]
    if phase == "chunking":
        return Group(
            head, Text(f"✂️  detecting scenes and extracting chunks… {fmt_seconds(snap['elapsed'])}"), *waiting
        )

    scenes, total, done = snap["scenes"], snap["total"], snap["done"]
    pct = f"{100 * done / total:.0f}%" if total else "0%"
    video = Text("Video  ")
    video.append_text(bar(done, total, 30))
    video.append(f"  {done}/{total}  {pct}  ⏱ {fmt_seconds(snap['elapsed'])}")
    lines = [head, video]
    k = current_scene(scenes)
    if k is not None:
        row = scenes[k]
        ok = sum(row.count(s) for s in "#c")
        scene = Text("Scene  ")
        scene.append_text(bar(ok, len(row), 30, "yellow"))
        scene.append(f"  {ok}/{len(row)}  scene {k + 1}/{len(scenes)}")
        lines.append(scene)
    failed = sum(row.count("x") for row in scenes)
    if failed:
        lines.append(Text(f"⚠️  {failed} chunk(s) failed, retrying", style="red"))
    lines += waiting + [Text(""), chunk_map(scenes)]
    return Group(*lines)


def fetch(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(f"{url}/api/progress", timeout=2) as response:
            return json.load(response)
    except Exception:
        return None


def line_level(line: str) -> str | None:
    """Level of a log record's first line; None for continuation lines (tracebacks, stderr)."""
    m = LEVEL_RE.match(line)
    return m.group(1) if m else None


def log_line(line: str, level: str | None) -> Text:
    """Colour a log line by its level."""
    return Text(line.rstrip("\n"), style=LEVEL_STYLE.get(level or "", ""))


def follow(log: Path, console: Console, url: str, min_level: str = "INFO", interval: float = 0.5) -> None:
    """Print new log lines of at least ``min_level``; keep the panel refreshed on a terminal."""
    threshold = LEVELS[min_level]
    while not log.exists():
        time.sleep(0.2)
    live = Live(render_panel(None), console=console, refresh_per_second=4, transient=True) \
        if console.is_terminal else None
    with log.open() as fh:
        fh.seek(0, 2)  # like `tail -n 0 -f`
        if live:
            live.start()
        try:
            last_poll = 0.0
            peaks: dict[str, int] = {}
            level: str | None = "INFO"
            while True:
                line = fh.readline()
                if line:
                    level = line_level(line) or level  # continuation lines follow their record
                    if LEVELS.get(level or "INFO", 20) >= threshold:
                        console.print(log_line(line, level), soft_wrap=True, markup=False, highlight=False)
                    continue
                if live and time.time() - last_poll >= interval:
                    snap = fetch(url)
                    for pool in (snap or {}).get("pools", []):  # queue-bar scale: peak since last empty
                        q = pool["queue"]
                        peaks[pool["id"]] = max(peaks.get(pool["id"], 0), q) if q else 0
                    live.update(render_panel(snap, console.width, peaks))
                    last_poll = time.time()
                time.sleep(0.1)
        finally:
            if live:
                live.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, required=True, help="backend log file to follow")
    ap.add_argument("--url", default="http://127.0.0.1:8001", help="backend base URL")
    ap.add_argument("--level", default="INFO", choices=list(LEVELS), help="lowest log level to print")
    args = ap.parse_args()
    try:
        follow(args.log, Console(), args.url, args.level)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
