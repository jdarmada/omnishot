"""Formatting and extraction metadata for ingestion logs."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.lib import chunk_video as chunking
from backend.lib.ingest_logging import timestamp, window_description, window_summary


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00.000"),
        (28.5, "00:28.500"),
        (59.9996, "01:00.000"),
        (3599.9996, "01:00:00.000"),
        (3661.234, "01:01:01.234"),
        (360000, "100:00:00.000"),
    ],
)
def test_timestamp(seconds, expected):
    assert timestamp(seconds) == expected


def test_window_description_and_legacy_defaults():
    chunk = SimpleNamespace(scene_index=2, position="middle", start_sec=28.5, end_sec=31.5)
    assert window_description(chunk) == "Shot 03 · middle · 00:28.500 → 00:31.500 · 3s"
    legacy = SimpleNamespace(start_sec=0, end_sec=1.5)
    assert window_description(legacy) == "Shot 01 · full · 00:00.000 → 00:01.500 · 1.5s"
    assert window_summary([legacy]) == (
        "1 shots · 1 windows · full: 1 · start: 0 · middle: 0 · end: 0 · indexed: 1.5s"
    )


def test_summary_counts_actual_emitted_windows():
    chunks = [
        SimpleNamespace(scene_index=scene, position=position, start_sec=0, end_sec=3)
        for scene in range(8)
        for position in ("start", "middle", "end")
        if position == "start" or (position == "middle" and scene < 4)
        or (position == "end" and scene < 7)
    ]
    chunks[-1].end_sec = 0.1
    chunks[-2].end_sec = 0.1
    assert window_summary(iter(chunks)) == (
        "8 shots · 19 windows · full: 0 · start: 8 · middle: 4 · end: 7 · indexed: 51.2s"
    )
    assert window_summary([]) == (
        "0 shots · 0 windows · full: 0 · start: 0 · middle: 0 · end: 0 · indexed: 0s"
    )


def _mock_extraction(monkeypatch, tmp_path, ranges):
    scenes = [
        (Mock(get_seconds=Mock(return_value=start)), Mock(get_seconds=Mock(return_value=end)))
        for start, end in ranges
    ]
    monkeypatch.setattr(chunking, "detect", Mock(return_value=scenes))
    monkeypatch.setattr(chunking, "_frame_rate", Mock(return_value=24.0))
    extract = Mock()
    monkeypatch.setattr(chunking, "_ffmpeg_extract", extract)
    source = tmp_path / "sample.mp4"
    source.write_bytes(b"sample")
    return source, extract


def test_scene_metadata_and_logs_use_original_offsets(monkeypatch, tmp_path, caplog):
    ranges = [(0, 2.5), (2.5, 2.5), (24, 36), (40, 44)]
    source, extract = _mock_extraction(monkeypatch, tmp_path, ranges)
    with caplog.at_level(logging.DEBUG, logger="omnishot"):
        chunks = chunking.chunk_video(source, tmp_path / "chunks")

    assert [(c.scene_index, c.position) for c in chunks] == [
        (0, "full"), (2, "start"), (2, "middle"), (2, "middle"), (2, "end"), (3, "start"), (3, "end"),
    ]
    for chunk in chunks:
        assert (chunk.scene_start_sec, chunk.scene_end_sec) == ranges[chunk.scene_index]
    assert extract.call_count == 7
    messages = caplog.messages
    assert "sample.mp4 · Shot 01 · full · 00:00.000 → 00:02.500 · 2.5s" in messages
    assert "sample.mp4 · Shot 03 · 00:24.000 → 00:36.000 · duration 12s" in messages
    assert "sample.mp4 · Shot 03 · middle · 00:27.000 → 00:30.000 · 3s" in messages
    assert "sample.mp4 · Shot 04 · end · 00:42.000 → 00:44.000 · 2s" in messages
    assert "sample.mp4 · Shot 03 · skipped: 0s" in messages
    assert "sample.mp4 · Shot 01 · skipped: 0s" in messages
    assert not any("Shot 02" in message for message in messages)
    assert window_summary(chunks) == (
        "3 shots · 7 windows · full: 1 · start: 2 · middle: 2 · end: 2 · indexed: 18.5s"
    )


def test_scene_without_a_source_frame_is_skipped(monkeypatch, tmp_path, caplog):
    source, extract = _mock_extraction(monkeypatch, tmp_path, [(50.01, 50.02), (60, 63)])
    with caplog.at_level(logging.DEBUG, logger="omnishot"):
        chunks = chunking.chunk_video(source, tmp_path / "chunks")

    assert [(c.scene_index, c.position) for c in chunks] == [(1, "full")]
    assert extract.call_count == 1
    assert not any("Shot 01" in message for message in caplog.messages)
    assert window_summary(chunks) == (
        "1 shots · 1 windows · full: 1 · start: 0 · middle: 0 · end: 0 · indexed: 3s"
    )


def test_scene_detection_progress_names_the_video(monkeypatch, tmp_path, caplog):
    source, _ = _mock_extraction(monkeypatch, tmp_path, [(0, 2), (2, 5)])
    monkeypatch.setattr(chunking, "_duration", Mock(return_value=135.0))
    with caplog.at_level(logging.INFO, logger="omnishot"):
        chunking.chunk_video(source, tmp_path / "chunks")
    assert f"{source.name} [2m15s] 🔍 Detecting scenes..." in caplog.messages
    assert f"{source.name} [2m15s] 🎞️  2 scenes detected → 2 chunks to embed" in caplog.messages

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="omnishot"):
        chunking.chunk_video(source, tmp_path / "chunks")
    assert chunking.detect.call_count == 1  # second run reads the saved scenes
    assert f"{source.name} [2m15s] 🎞️  2 scenes loaded from cache → 2 chunks to embed" in caplog.messages
    assert not any("Detecting scenes" in m for m in caplog.messages)


def test_invalid_scenes_do_not_log_durations(monkeypatch, tmp_path, caplog):
    source, extract = _mock_extraction(
        monkeypatch, tmp_path, [(1, 1), (5, 2), (0, float("nan")), (0, float("inf"))],
    )
    with caplog.at_level(logging.INFO, logger="omnishot"):
        chunks = chunking.chunk_video(source, tmp_path / "chunks")
    assert chunks == []
    extract.assert_not_called()
    assert not [m for m in caplog.messages if "Shot" in m or "duration" in m]
