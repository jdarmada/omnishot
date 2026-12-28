"""Chunk-level progress of the clip being embedded, and its API."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend import app as app_module
from backend.lib.progress import CACHED, DONE, EMBEDDING, FAILED, IngestProgress

client = TestClient(app_module.app)


def test_progress_lifecycle():
    p = IngestProgress()
    assert p.snapshot()["phase"] == "idle"
    p.begin("a.mp4")
    assert p.snapshot()["phase"] == "chunking"
    p.start("24s", [["a", "b"], ["c"]], cached={"a"})
    assert p.snapshot()["scenes"] == ["c.", "."]
    p.mark("b", EMBEDDING)
    assert p.snapshot()["scenes"][0] == "c~"
    p.mark("b", DONE)
    p.mark("c", FAILED)
    snap = p.snapshot()
    assert (snap["scenes"], snap["total"], snap["done"]) == (["c#", "x"], 3, 2)
    assert snap["clip"] == "a.mp4" and snap["video_len"] == "24s"
    p.finish()
    assert p.snapshot()["clip"] is None


def test_unknown_chunk_is_ignored():
    p = IngestProgress()
    p.start("1s", [["a"]], set())
    p.mark("nope", DONE)
    assert p.snapshot()["scenes"] == ["."]


def test_api_progress_serves_the_snapshot(monkeypatch):
    fake = IngestProgress()
    fake.begin("x.mp4")
    fake.start("5s", [["a"]], {"a"})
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
    monkeypatch.setattr(app_module, "chunk_video", lambda *a: chunks)
    monkeypatch.setattr(app_module, "_embed_cache", {"w0": [1.0]})
    monkeypatch.setattr(app_module, "_save_manifest", lambda m: None)
    monkeypatch.setattr(app_module, "make_video_input", lambda p: seen.append(fake.snapshot()["scenes"]) or {})
    monkeypatch.setattr(app_module, "jina", SimpleNamespace(embed=lambda *a, **k: [[1.0]]))
    app_module._ingest_clip(clip, tmp_path, {})
    assert seen == [["c~", "."], ["c#", "~"]]  # cached chunk shown, then each embed in turn
    assert fake.snapshot()["clip"] is None  # cleared when the clip is done
