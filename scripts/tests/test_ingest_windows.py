"""Regression coverage for replacing legacy scene documents during batch ingest."""

import json
from types import SimpleNamespace

import pytest

from scripts import ingest


def test_remove_obsolete_chunks_keeps_retained_and_external_files(monkeypatch, tmp_path):
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    old = chunks_dir / "old.mp4"
    old.write_bytes(b"old")
    retained = chunks_dir / "new.mp4"
    retained.write_bytes(b"new")
    external = tmp_path / "source.mp4"
    external.write_bytes(b"source")
    previous = {
        "chunk_ids": ["old", "external", "new"],
        "chunk_paths": {"old": str(old), "external": str(external), "new": str(retained)},
    }
    deleted = []
    monkeypatch.setattr(ingest, "delete_ids", lambda es, index, ids: deleted.extend(ids))
    ingest.remove_obsolete_chunks(None, ["test"], previous, [SimpleNamespace(chunk_id="new")], chunks_dir)
    assert set(deleted) == {"old", "external"}
    assert not old.exists()
    assert retained.exists()
    assert external.exists()


@pytest.mark.parametrize("partial_first", [False, True])
def test_batch_replaces_legacy_embeddings_and_manifest(monkeypatch, tmp_path, partial_first, caplog):
    clips = tmp_path / "clips"
    clips.mkdir()
    clip = clips / "ski.mp4"
    clip.write_bytes(b"source")
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    old = chunks_dir / "old.mp4"
    old.write_bytes(b"old")
    previous = {
        "key": ingest.clip_key(clip), "source": str(clip),
        "chunk_ids": ["ski__scene__000"], "chunk_paths": {"ski__scene__000": str(old)},
    }
    ingest.save_watch_manifest(chunks_dir, {clip.name: previous})
    cache_path = chunks_dir / "cache.json"
    cache_path.write_text(json.dumps({
        "ski__scene__000": [99.0],
        "ski__000__00": [77.0],
    }))
    chunk = SimpleNamespace(
        chunk_id="ski__000__00", clip_id="ski", path=chunks_dir / "new.mp4",
        start_sec=0.0, end_sec=3.0, duration=3.0, strategy=ingest.CHUNKING_VERSION,
    )
    events = []
    es = SimpleNamespace(indices=SimpleNamespace(refresh=lambda **kwargs: None))
    monkeypatch.setattr(ingest, "VARIANTS", ingest.VARIANTS[:1])  # one index keeps the event log readable
    monkeypatch.setattr(
        ingest, "delete_ids", lambda es, index, ids: events.extend(("delete", i) for i in ids)
    )
    monkeypatch.setattr(ingest, "es_client", lambda: es)
    monkeypatch.setattr(ingest, "create_index", lambda *args, **kwargs: None)
    monkeypatch.setattr(ingest, "chunk_video", lambda *args: [chunk])
    monkeypatch.setattr(ingest, "make_video_input", lambda path: {"video": "proxy"})

    def embed(*args, **kwargs):
        events.append(("embed", chunk.chunk_id))
        return [[1.0]]

    monkeypatch.setattr(ingest, "JinaClient", lambda: SimpleNamespace(embed=embed))

    def index(es, name, docs):
        assert docs[0].strategy == ingest.CHUNKING_VERSION
        assert docs[0].embedding == [1.0]
        events.append(("index", docs[0].chunk_id))
        if partial_first and sum(event[0] == "index" for event in events) == 1:
            return 0
        return len(docs)

    monkeypatch.setattr(ingest, "bulk_index", index)
    monkeypatch.setattr(ingest.sys, "argv", [
        "ingest.py", "--clips", str(clips), "--chunks-dir", str(chunks_dir), "--cache", str(cache_path),
    ])
    ingest.main()
    if partial_first:
        pending = ingest.load_watch_manifest(chunks_dir)[clip.name]
        assert pending["chunking_version"] == f"{ingest.CHUNKING_VERSION}:pending"
        first_id = chunk.chunk_id
        assert set(pending["chunk_ids"]) == {"ski__scene__000", first_id}
        assert old.exists()
        # A source edit must not strand documents committed by the first request.
        clip.write_bytes(b"changed source")
        chunk.chunk_id = "ski__001__00"
        ingest.main()
        assert events[:4] == [
            ("embed", first_id), ("index", first_id), ("embed", chunk.chunk_id), ("index", chunk.chunk_id),
        ]
        assert set(events[4:]) == {("delete", "ski__scene__000"), ("delete", first_id)}
    else:
        assert events == [("embed", chunk.chunk_id), ("index", chunk.chunk_id), ("delete", "ski__scene__000")]
    assert not old.exists()
    manifest = ingest.load_watch_manifest(chunks_dir)[clip.name]
    assert manifest["chunking_version"] == ingest.CHUNKING_VERSION
    assert manifest["chunk_ids"] == [chunk.chunk_id]
    assert json.loads(cache_path.read_text()) == {chunk.chunk_id: [1.0]}
    assert "1 shots · 1 windows · full: 1 · start: 0 · middle: 0 · end: 0 · indexed: 3s" in caplog.text
    assert "searchable" not in caplog.text


def test_batch_keeps_previous_documents_on_embedding_failure(monkeypatch, tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    clip = clips / "ski.mp4"
    clip.write_bytes(b"source")
    chunks_dir = tmp_path / "chunks"
    manifest = {clip.name: {"key": "legacy", "chunk_ids": ["old"], "chunk_paths": {}}}
    ingest.save_watch_manifest(chunks_dir, manifest)
    es = SimpleNamespace(indices=SimpleNamespace(refresh=lambda **kwargs: None))
    monkeypatch.setattr(ingest, "es_client", lambda: es)
    monkeypatch.setattr(ingest, "create_index", lambda *args, **kwargs: None)
    monkeypatch.setattr(ingest, "chunk_video", lambda *args: [
        SimpleNamespace(chunk_id="new", path=clip, start_sec=0, end_sec=3),
    ])

    def fail(path):
        raise RuntimeError("temporary embedding failure")

    monkeypatch.setattr(ingest, "make_video_input", fail)
    monkeypatch.setattr(ingest, "JinaClient", lambda: None)
    monkeypatch.setattr(ingest.sys, "argv", ["ingest.py", "--clips", str(clips), "--chunks-dir", str(chunks_dir)])
    ingest.main()
    assert ingest.load_watch_manifest(chunks_dir) == manifest
