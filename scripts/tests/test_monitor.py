"""Rendering of the terminal monitor panel."""

from rich.console import Console

from scripts import monitor

SNAP = {
    "phase": "embedding", "clip": "ski.mp4", "video_len": "2m15s", "elapsed": 75.0,
    "total": 9, "done": 5, "scenes": ["#", "c#~", "x..", "..."],
}


def _text(renderable, width=80):
    console = Console(width=width, record=True, force_terminal=False)
    console.print(renderable)
    return console.export_text()


def test_panel_shows_video_scene_and_map():
    out = _text(monitor.render_panel(SNAP))
    assert "ski.mp4 [2m15s]" in out
    assert "5/9  56%" in out and "⏱ 1m15s" in out
    assert "scene 2/4" in out  # the scene being embedded
    assert "▕█▏ ▕███▏ ▕█░░▏ ▕░░░▏" in out
    assert "1 chunk(s) failed" in out


def test_panel_states():
    assert "offline" in _text(monitor.render_panel(None))
    assert "watching" in _text(monitor.render_panel({"clip": None, "phase": "idle"}))
    chunking = {"clip": "a.mp4", "phase": "chunking", "elapsed": 3.0, "video_len": None}
    assert "detecting scenes" in _text(monitor.render_panel(chunking))


def test_map_wraps_whole_scenes():
    snap = {**SNAP, "scenes": ["#" * 10] * 12, "total": 120, "done": 120}
    lines = [ln for ln in _text(monitor.render_panel(snap), width=40).splitlines() if "▕" in ln]
    assert len(lines) > 1
    assert all(ln.count("▕") == ln.count("▏") for ln in lines)  # a scene is never split


def test_line_level_and_continuations():
    assert monitor.line_level("2026-12-28 17:07:42,859 WARNING a.mp4 failed") == "WARNING"
    assert monitor.line_level("2026-12-28 17:07:42,859 INFO    a.mp4 ok") == "INFO"
    assert monitor.line_level("INFO:     Started server process [1]") == "INFO"
    assert monitor.line_level("Traceback (most recent call last):") is None
    assert monitor.line_level("INFORMATION is not a level") is None


def test_library_bar_is_capped_at_80_steps():
    wide = _text(monitor.render_panel({**SNAP, "library": {"total": 500, "done": 250}}, 200), width=200)
    first = wide.splitlines()[0]
    assert first.startswith("Library ") and "250/500  50%" in first
    assert first.count("█") + first.count("░") == 80
    few = _text(monitor.render_panel({**SNAP, "library": {"total": 12, "done": 3}}, 200), width=200).splitlines()[0]
    assert few.count("█") + few.count("░") == 12  # one step per video below the cap
    narrow = _text(monitor.render_panel({**SNAP, "library": {"total": 86, "done": 1}}, 50), width=50).splitlines()[0]
    assert len(narrow) <= 50


def test_library_bar_shown_while_idle_and_hidden_when_empty():
    idle = {"clip": None, "phase": "idle", "library": {"total": 4, "done": 4}}
    out = _text(monitor.render_panel(idle))
    assert "4/4  100%" in out and "watching" in out
    assert "Library" not in _text(monitor.render_panel({**SNAP, "library": {"total": 0, "done": 0}}))
