from pathlib import Path
from types import SimpleNamespace

import pytest

from backend import app as app_module


def _plan(chunks):
    return SimpleNamespace(chunks=chunks, extract=lambda c: None)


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


def test_incomplete_embedding_keeps_clip_queued(monkeypatch, tmp_path, caplog):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")
    chunk = SimpleNamespace(
        chunk_id="new-window", clip_id="clip", path=tmp_path / "chunk.mp4",
        start_sec=0, end_sec=3, duration=3, strategy=app_module.CHUNKING_VERSION,
    )
    monkeypatch.setattr(app_module, "plan_video", lambda *args, **kw: _plan([chunk]))
    monkeypatch.setattr(app_module, "_embed_cache", {})
    monkeypatch.setattr(app_module, "_save_manifest", lambda manifest: None)

    def proxy(path):
        raise RuntimeError("temporary failure")

    monkeypatch.setattr(app_module, "make_video_input", proxy)
    monkeypatch.setattr(app_module.pipeline, "retry_delay", 0)
    manifest = {}
    with caplog.at_level("DEBUG", logger="omnishot"):
        pending = app_module._ingest_clip(clip, tmp_path, manifest)
    assert pending == 1
    assert " · embedded" not in caplog.text
    assert "[1/1] ⚠️  chunk 1/1 of scene 1/1 failed" in caplog.text
    assert "attempt 1/3), requeued" in caplog.text
    assert "attempt 3/3), left pending" in caplog.text
    assert manifest == {}


def test_failed_chunk_is_requeued_and_embedded_chunks_are_kept(monkeypatch, tmp_path, caplog):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")
    chunks = [
        SimpleNamespace(
            chunk_id=f"w{i}", clip_id="clip", path=tmp_path / f"{i}.mp4",
            start_sec=i * 3, end_sec=i * 3 + 3, duration=3, strategy=app_module.CHUNKING_VERSION,
            scene_index=0, scene_end_sec=9, position=position,
        )
        for i, position in enumerate(["start", "middle", "end"])
    ]
    monkeypatch.setattr(app_module, "plan_video", lambda *args, **kw: _plan(chunks))
    monkeypatch.setattr(app_module, "_embed_cache", {})
    monkeypatch.setattr(app_module, "_save_manifest", lambda manifest: None)
    monkeypatch.setattr(app_module.pipeline, "retry_delay", 0)
    calls: list[str] = []
    failing = {"w1"}  # w1 fails on every call

    def proxy(path):
        calls.append(path.name)
        if path.name == "1.mp4" and "w1" in failing:
            raise RuntimeError("500")
        return {"video": path.name}

    monkeypatch.setattr(app_module, "make_video_input", proxy)
    monkeypatch.setattr(app_module, "jina", SimpleNamespace(embed=lambda *a, **k: [[1.0]]))
    manifest = {}
    with caplog.at_level("INFO", logger="omnishot"):
        assert app_module._ingest_clip(clip, tmp_path, manifest) == 1
    # The failed chunk went back to the end of the queue, after the others.
    assert calls == ["0.mp4", "1.mp4", "2.mp4", "1.mp4", "1.mp4"]
    entry = manifest["clip.mp4"]
    assert entry["chunk_ids"] == ["w0", "w2"]  # embedded chunks are indexed anyway
    assert entry["incomplete"] is True
    assert entry["pending_paths"] == [str(tmp_path / "1.mp4")]
    assert "[1/3] Embedded chunk 1/3 of scene 1/1" in caplog.text

    # Next pass: only the missing chunk is sent to Jina, and the flag goes away.
    failing.clear()
    calls.clear()
    assert app_module._ingest_clip(clip, tmp_path, manifest) == 0
    assert calls == ["1.mp4"]
    assert manifest["clip.mp4"]["chunk_ids"] == ["w0", "w1", "w2"]
    assert "incomplete" not in manifest["clip.mp4"]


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
    monkeypatch.setattr(app_module, "plan_video", lambda *args, **kw: _plan(chunks))
    monkeypatch.setattr(app_module, "_embed_cache", {chunks[0].chunk_id: [1.0]})
    monkeypatch.setattr(app_module, "_save_manifest", lambda manifest: None)
    monkeypatch.setattr(app_module, "make_video_input", lambda path: {"video": "proxy"})
    monkeypatch.setattr(app_module, "jina", SimpleNamespace(embed=lambda *args, **kwargs: [[1.0]]))
    messages = []
    monkeypatch.setattr(app_module, "log_event", messages.append)
    manifest = {}
    with caplog.at_level(level, logger="omnishot"):
        app_module._ingest_clip(clip, tmp_path, manifest)
    assert messages == [
        "ski.mp4 → 2 shots · 3 windows · full: 1 · start: 1 · middle: 0 · end: 1 · indexed: 7s · embedded"
    ]
    entry = manifest["ski.mp4"]
    assert entry["chunk_ids"] == ["window-0", "window-1", "window-2"]
    assert entry["chunk_meta"]["window-1"]["start_sec"] == 2
    debug_text = "\n".join(record.getMessage() for record in caplog.records if record.levelname == "DEBUG")
    for detail in ("proxy ready", "embedding ready", "already embedded (cache)", " · embedded"):
        assert (detail in debug_text) == (level == "DEBUG")


def test_embeddings_survive_a_process_stop_mid_clip(monkeypatch, tmp_path):
    from backend.lib.embed_store import EmbedStore

    clip = tmp_path / "ski.mp4"
    clip.write_bytes(b"source")
    chunks = [
        SimpleNamespace(
            chunk_id=f"ski__000__{i:02d}", clip_id="ski", path=tmp_path / f"{i}.mp4", start_sec=i,
            end_sec=i + 1, duration=1, strategy=app_module.CHUNKING_VERSION, scene_index=0,
            scene_end_sec=4, position="full",
        )
        for i in range(4)
    ]
    store = EmbedStore(tmp_path / "chunks")
    monkeypatch.setattr(app_module, "plan_video", lambda *a, **kw: _plan(chunks))
    monkeypatch.setattr(app_module, "_embed_cache", store)
    monkeypatch.setattr(app_module, "_save_manifest", lambda m: None)
    monkeypatch.setattr(app_module, "make_video_input", lambda p: {"video": p.name})

    def embed(inputs, **kwargs):
        if inputs[0]["video"] == "2.mp4":
            raise KeyboardInterrupt  # Ctrl+C in the middle of the clip
        return [[float(inputs[0]["video"][0])]]

    monkeypatch.setattr(app_module, "jina", SimpleNamespace(embed=embed))
    with pytest.raises(KeyboardInterrupt):
        app_module._ingest_clip(clip, tmp_path, {})

    # Each vector was written as soon as Jina answered: a restart finds them.
    fresh = EmbedStore(tmp_path / "chunks")
    assert [cid in fresh for cid in (c.chunk_id for c in chunks)] == [True, True, False, False]
    assert fresh["ski__000__01"] == [1.0]
    assert sorted(p.name for p in (tmp_path / "chunks" / "ski").iterdir()) == [
        "ski__000__00.json", "ski__000__01.json",
    ]  # no temp file left behind

    # The next pass only sends the missing chunks to Jina.
    sent = []
    monkeypatch.setattr(
        app_module, "jina", SimpleNamespace(embed=lambda inputs, **kw: sent.append(inputs[0]["video"]) or [[9.0]])
    )
    assert app_module._ingest_clip(clip, tmp_path, {}) == 0
    assert sent == ["2.mp4", "3.mp4"]
