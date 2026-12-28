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


def test_panel_lists_the_clips_queued_behind_the_embedding_one():
    snap = {**SNAP, "next": [{"clip": "b.mp4", "phase": "chunking"}, {"clip": "c.mp4", "phase": "embedding"}]}
    out = _text(monitor.render_panel(snap))
    assert "Next   ✂️  chunking b.mp4" in out
    assert "Next   ⏳ embedding c.mp4" in out
    chunking = {"clip": "a.mp4", "phase": "chunking", "elapsed": 3.0, "video_len": None,
                "next": [{"clip": "b.mp4", "phase": "chunking"}]}
    assert "Next   ✂️  chunking b.mp4" in _text(monitor.render_panel(chunking))


def _thread(name, state, task="", elapsed=0.0, last="", ago=None):
    return {"name": name, "state": state, "task": task, "elapsed": elapsed, "last": last, "last_ago": ago}


POOLS = [
    {"id": "chunker", "label": "CHUNKER", "unit": "clips", "size": 1, "busy": 1, "queue": 3, "rate_per_min": 0.8,
     "threads": [_thread("chunker", "busy", "a.mp4 · extracting chunks 14/41", 8)]},
    {"id": "embed", "label": "EMBED", "unit": "chunks", "size": 3, "busy": 3, "queue": 27, "rate_per_min": 144,
     "threads": [
         _thread("embed-1", "busy", "a.mp4 · scene 12/40 · chunk 3/5", 1.2),
         _thread("embed-2", "wait", "a.mp4 · scene 9/40 · chunk 2/2 · retry 2/3 in 4s (429)", 3.0),
         _thread("embed-3", "error", "boom", 1.0)]},
    {"id": "indexer", "label": "INDEXER", "unit": "clips", "size": 1, "busy": 0, "queue": 0, "rate_per_min": 0.5,
     "threads": [_thread("indexer", "idle", last="b.mp4  flat ✓ hnsw ✓", ago=12)]},
]


def test_pools_show_one_line_per_thread_grouped_by_pool():
    snap = {**SNAP, "pools": POOLS, "next": [{"clip": "z.mp4", "phase": "chunking"}]}
    out = _text(monitor.render_panel(snap, 100), 100)
    lines = out.splitlines()
    assert any(ln.startswith("CHUNKER") and "1/1" in ln and "3 clips" in ln and "0.8 clips/min" in ln for ln in lines)
    assert any(ln.startswith("EMBED") and "3/3" in ln and "27 chunks" in ln and "2.4 chunks/s" in ln and "⚠️" in ln
               for ln in lines)
    assert any("embed-1 ▶ a.mp4 · scene 12/40 · chunk 3/5" in ln and ln.rstrip().endswith("1.2s") for ln in lines)
    assert any("embed-2 ⏸" in ln and "retry 2/3 in 4s (429)" in ln for ln in lines)
    assert any("embed-3 ❌" in ln for ln in lines)
    assert any("indexer 💤 last: b.mp4  flat ✓ hnsw ✓  12s ago" in ln for ln in lines)
    assert "Next" not in out  # the pools already show what is waiting
    order = [i for i, ln in enumerate(lines) if ln.startswith(("CHUNKER", "EMBED", "INDEXER"))]
    assert order == sorted(order) and len(order) == 3


def test_pool_lines_fit_the_terminal_width_and_scale_queue_bars_on_the_peak():
    for width in (60, 100):
        for line in monitor.pool_lines(POOLS[1], width):
            assert len(line.plain) <= width + 2
    low = monitor.pool_lines(POOLS[1], 100, peak=27)[0].plain
    high = monitor.pool_lines(POOLS[1], 100, peak=270)[0].plain
    assert low.count("█") > high.count("█")  # the same queue looks smaller against a higher peak
