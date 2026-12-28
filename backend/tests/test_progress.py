"""Chunk-level progress of the clip being embedded, and its API."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend import app as app_module
from backend.lib.progress import CACHED, DONE, EMBEDDING, FAILED, IngestProgress

client = TestClient(app_module.app)


def _plan(chunks):
    return SimpleNamespace(chunks=chunks, extract=lambda c: None)


def test_progress_lifecycle():
    p = IngestProgress()
    assert p.snapshot()["phase"] == "idle"
    p.begin("a.mp4")
    assert p.snapshot()["phase"] == "chunking"
    p.start("a.mp4", "24s", [["a", "b"], ["c"]], cached={"a"})
    assert p.snapshot()["scenes"] == ["c.", "."]
    p.mark("a.mp4", "b", EMBEDDING)
    assert p.snapshot()["scenes"][0] == "c~"
    p.mark("a.mp4", "b", DONE)
    p.mark("a.mp4", "c", FAILED)
    snap = p.snapshot()
    assert (snap["scenes"], snap["total"], snap["done"]) == (["c#", "x"], 3, 2)
    assert snap["clip"] == "a.mp4" and snap["video_len"] == "24s"
    p.finish("a.mp4")
    assert p.snapshot()["clip"] is None


def test_the_embedding_clip_is_shown_and_the_others_listed():
    p = IngestProgress()
    p.begin("first.mp4")
    p.start("first.mp4", "10s", [["a"]], set())
    p.begin("second.mp4")  # chunked while the first one embeds
    snap = p.snapshot()
    assert (snap["clip"], snap["phase"]) == ("first.mp4", "embedding")
    assert snap["next"] == [{"clip": "second.mp4", "phase": "chunking"}]
    p.mark("second.mp4", "a", DONE)  # same chunk id in another clip: must not leak across runs
    assert p.snapshot()["scenes"] == ["."]
    p.finish("first.mp4")
    snap = p.snapshot()
    assert (snap["clip"], snap["phase"], snap["next"]) == ("second.mp4", "chunking", [])


def test_unknown_chunk_is_ignored():
    p = IngestProgress()
    p.start("x.mp4", "1s", [["a"]], set())
    p.mark("x.mp4", "nope", DONE)
    p.mark("other.mp4", "a", DONE)
    assert p.snapshot()["scenes"] == ["."]


def test_api_progress_serves_the_snapshot(monkeypatch):
    fake = IngestProgress()
    fake.begin("x.mp4")
    fake.start("x.mp4", "5s", [["a"]], {"a"})
    monkeypatch.setattr(app_module, "progress", fake)
    body = client.get("/api/progress").json()
    assert body["clip"] == "x.mp4"
    assert body["scenes"] == [CACHED]
    assert set(body["library"]) == {"total", "done"}


def test_library_counters_ignore_incomplete_and_missing_clips(monkeypatch):
    status = {}
    monkeypatch.setattr(app_module, "status", status)
    on_disk = {"a.mp4": 1, "b.mp4": 1, "c.mp4": 1, "d.mp4": 1}
    manifest = {"a.mp4": {}, "b.mp4": {"incomplete": True}, "c.mp4": {}, "gone.mp4": {}}
    app_module._refresh_library(on_disk, manifest)
    assert (status["library_total"], status["library_done"]) == (4, 2)


def test_ingest_updates_progress_and_clears_it(monkeypatch, tmp_path):
    clip = tmp_path / "ski.mp4"
    clip.write_bytes(b"source")
    chunks = [
        SimpleNamespace(
            chunk_id=f"w{i}", clip_id="ski", path=tmp_path / f"{i}.mp4", start_sec=i, end_sec=i + 1,
            duration=1, strategy=app_module.CHUNKING_VERSION, scene_index=scene, scene_end_sec=3,
            position="full",
        )
        for i, scene in enumerate([0, 0, 1])
    ]
    seen = []
    fake = IngestProgress()
    monkeypatch.setattr(app_module, "progress", fake)
    monkeypatch.setattr(app_module, "plan_video", lambda *a, **kw: _plan(chunks))
    monkeypatch.setattr(app_module, "_embed_cache", {"w0": [1.0]})
    monkeypatch.setattr(app_module, "_save_manifest", lambda m: None)
    monkeypatch.setattr(app_module, "make_video_input", lambda p: seen.append(fake.snapshot()["scenes"]) or {})
    monkeypatch.setattr(app_module.pipeline, "retry_delay", 0)
    monkeypatch.setattr(app_module, "jina", SimpleNamespace(embed=lambda *a, **k: [[1.0]]))
    app_module._ingest_clip(clip, tmp_path, {})
    assert seen == [["c~", "."], ["c#", "~"]]  # cached chunk shown, then each embed in turn
    assert fake.snapshot()["clip"] is None  # cleared when the clip is done
