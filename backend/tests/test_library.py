from pathlib import Path
from types import SimpleNamespace

import pytest

from backend import app as app_module


def test_set_library_missing_path(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        app_module.set_library(tmp_path / "does-not-exist")


def test_set_library_rejects_file(tmp_path: Path):
    f = tmp_path / "clip.mp4"
    f.write_bytes(b"not a folder")
    with pytest.raises(NotADirectoryError):
        app_module.set_library(f)


def test_set_library_same_path_is_noop(monkeypatch):
    # Re-pointing at the current library must not touch Elasticsearch.
    def boom(*args, **kwargs):
        raise AssertionError("corpus should not be cleared for a no-op switch")

    monkeypatch.setattr(app_module, "_clear_corpus", boom)
    current = app_module._watch_dir
    current.mkdir(parents=True, exist_ok=True)
    assert app_module.set_library(current) == current


def test_watch_key_relative_to_library(tmp_path: Path):
    clip = tmp_path / "sub" / "clip.mp4"
    clip.parent.mkdir()
    clip.write_bytes(b"x")
    assert app_module._watch_key(clip, tmp_path) == "sub/clip.mp4"


def test_watch_key_outside_library_falls_back_to_name(tmp_path: Path):
    outside = tmp_path / "clip.mp4"
    outside.write_bytes(b"x")
    other = tmp_path / "library"
    other.mkdir()
    assert app_module._watch_key(outside, other) == "clip.mp4"


def test_clip_key_changes_with_content(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"one")
    key1 = app_module._clip_key(clip)
    clip.write_bytes(b"one two three")
    key2 = app_module._clip_key(clip)
    assert key1 != key2


@pytest.mark.parametrize("failure", ["embed", "index"])
def test_incomplete_ingest_keeps_clip_queued(monkeypatch, tmp_path, failure, caplog):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")
    chunk = SimpleNamespace(
        chunk_id="new-window", clip_id="clip", path=tmp_path / "chunk.mp4",
        start_sec=0, end_sec=3, duration=3, strategy=app_module.CHUNKING_VERSION,
    )
    monkeypatch.setattr(app_module, "chunk_video", lambda *args: [chunk])
    monkeypatch.setattr(app_module, "_embed_cache", {})
    monkeypatch.setattr(app_module, "_save_embed_cache", lambda: None)
    monkeypatch.setattr(app_module, "_save_manifest", lambda manifest: None)

    def proxy(path):
        if failure == "embed":
            raise RuntimeError("temporary failure")
        return {"video": "proxy"}

    monkeypatch.setattr(app_module, "make_video_input", proxy)
    monkeypatch.setattr(app_module, "jina", SimpleNamespace(embed=lambda *args, **kwargs: [[1.0]]))
    monkeypatch.setattr(app_module, "bulk_index", lambda *args: 0)
    manifest = {}
    with caplog.at_level("DEBUG", logger="omnishot"):
        app_module._ingest_clip(clip, tmp_path, manifest)
    assert " · indexed" not in caplog.text
    assert " · searchable" not in caplog.text
    if failure == "embed":
        assert "Shot 01 · full · 00:00.000 → 00:03.000 · 3s · embedding failed · retry pending" in caplog.text
    if failure == "embed":
        assert manifest == {}
    else:
        assert manifest[clip.name]["chunking_version"] == f"{app_module.CHUNKING_VERSION}:pending"
        assert manifest[clip.name]["chunk_ids"] == [chunk.chunk_id]


@pytest.mark.parametrize("level", ["INFO", "DEBUG"])
def test_ingest_summary_and_debug_steps(monkeypatch, tmp_path, caplog, level):
    clip = tmp_path / "ski.mp4"
    clip.write_bytes(b"source")
    chunks = [
        SimpleNamespace(
            chunk_id=f"window-{i}", clip_id="ski", path=tmp_path / f"{i}.mp4",
            start_sec=start, end_sec=end, duration=end - start,
            strategy=app_module.CHUNKING_VERSION, scene_index=scene, position=position,
        )
        for i, (scene, position, start, end) in enumerate([
            (0, "full", 0, 2), (1, "start", 2, 5), (1, "end", 5, 7),
        ])
    ]
    monkeypatch.setattr(app_module, "chunk_video", lambda *args: chunks)
    monkeypatch.setattr(app_module, "_embed_cache", {chunks[0].chunk_id: [1.0]})
    monkeypatch.setattr(app_module, "_save_embed_cache", lambda: None)
    monkeypatch.setattr(app_module, "_save_manifest", lambda manifest: None)
    monkeypatch.setattr(app_module, "make_video_input", lambda path: {"video": "proxy"})
    monkeypatch.setattr(app_module, "jina", SimpleNamespace(embed=lambda *args, **kwargs: [[1.0]]))
    monkeypatch.setattr(app_module, "bulk_index", lambda *args: len(chunks))
    monkeypatch.setattr(app_module, "es", SimpleNamespace(indices=SimpleNamespace(refresh=lambda **kwargs: None)))
    messages = []
    monkeypatch.setattr(app_module, "log_event", messages.append)
    with caplog.at_level(level, logger="omnishot"):
        app_module._ingest_clip(clip, tmp_path, {})
    assert messages == [
        "ski.mp4 → 2 shots · 3 windows · full: 1 · start: 1 · middle: 0 · end: 1 · indexed: 7s · searchable"
    ]
    debug_text = "\n".join(record.getMessage() for record in caplog.records if record.levelname == "DEBUG")
    for detail in ("proxy ready", "embedding ready", "embedding cached", " · indexed"):
        assert (detail in debug_text) == (level == "DEBUG")
