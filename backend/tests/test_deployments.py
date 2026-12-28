import pytest

from backend import app as app_module
from backend.lib.index_elastic import es_client


def _entry(clip: str, n_chunks: int) -> dict:
    ids = [f"{clip}__scene__{i:03d}" for i in range(n_chunks)]
    return {
        "key": f"{clip}.mp4:1:1",
        "chunking_version": app_module.CHUNKING_VERSION,
        "source": f"/library/{clip}.mp4",
        "chunk_ids": ids,
        "chunk_paths": {cid: f"/chunks/{cid}.mp4" for cid in ids},
    }


def _full_entry(clip: str, n_chunks: int) -> dict:
    e = _entry(clip, n_chunks)
    e["chunk_meta"] = {cid: {"clip_id": clip} for cid in e["chunk_ids"]}
    return e


class FakeES:
    """Pretends only `present` ids exist, in any index."""

    def __init__(self, present: set):
        self.present = present

    def mget(self, index=None, ids=None, source_includes=None):
        return {
            "docs": [
                {"_id": i, "found": i in self.present, "_source": {"embedding": [1.0]}}
                for i in ids
            ]
        }


def _prepare(monkeypatch, cache_ids):
    monkeypatch.setattr(app_module, "_embed_cache", dict.fromkeys(cache_ids, [1.0]))
    monkeypatch.setattr(app_module, "_save_manifest", lambda manifest: None)


def test_reconcile_keeps_clips_ready_locally(monkeypatch):
    manifest = {"a.mp4": _full_entry("a", 2)}
    _prepare(monkeypatch, manifest["a.mp4"]["chunk_ids"])
    app_module._reconcile_manifest(manifest)
    assert list(manifest) == ["a.mp4"]


def test_reconcile_requeues_clip_missing_embeddings(monkeypatch):
    manifest = {"a.mp4": _full_entry("a", 2), "b.mp4": _full_entry("b", 2)}
    _prepare(monkeypatch, manifest["a.mp4"]["chunk_ids"] + ["b__scene__000"])
    app_module._reconcile_manifest(manifest)
    assert list(manifest) == ["a.mp4"]


def test_reconcile_requeues_single_index_manifest_entries(monkeypatch):
    # Entries written before per-index support carry no chunk metadata.
    manifest = {"a.mp4": _entry("a", 1)}
    _prepare(monkeypatch, manifest["a.mp4"]["chunk_ids"])
    app_module._reconcile_manifest(manifest)
    assert manifest == {}


def test_reconcile_removes_legacy_chunking_and_cache(monkeypatch, tmp_path):
    from backend.lib.embed_store import EmbedStore

    clip_dir = tmp_path / "a"
    clip_dir.mkdir()
    chunk = clip_dir / "a__scene__000.mp4"
    chunk.write_bytes(b"old chunk")
    entry = _full_entry("a", 2)
    entry.pop("chunking_version")
    entry["chunk_paths"] = {entry["chunk_ids"][0]: str(chunk)}
    manifest = {"a.mp4": entry}
    monkeypatch.setattr(app_module, "CHUNKS_DIR", tmp_path)
    monkeypatch.setattr(app_module, "_save_manifest", lambda m: None)
    store = EmbedStore(tmp_path)
    store[entry["chunk_ids"][0]] = [1.0]
    monkeypatch.setattr(app_module, "_embed_cache", store)
    app_module._reconcile_manifest(manifest)
    assert not clip_dir.exists()  # chunk files and embeddings go with the clip's folder
    assert entry["chunk_ids"][0] not in store
    assert manifest == {}


def test_backfill_copies_vectors_from_elasticsearch(monkeypatch):
    manifest = {"a.mp4": _full_entry("a", 2)}
    _prepare(monkeypatch, [])
    monkeypatch.setattr(app_module, "es", FakeES({"a__scene__000", "a__scene__001"}))
    app_module._backfill_embed_cache(manifest)
    assert set(app_module._embed_cache) == {"a__scene__000", "a__scene__001"}


def test_backfill_tolerates_missing_source_indexes(monkeypatch):
    class NoIndexES:
        def mget(self, **kw):
            raise RuntimeError("index_not_found")

    manifest = {"a.mp4": _full_entry("a", 1)}
    _prepare(monkeypatch, [])
    monkeypatch.setattr(app_module, "es", NoIndexES())
    app_module._backfill_embed_cache(manifest)
    assert app_module._embed_cache == {}


def test_es_client_requires_config(monkeypatch):
    monkeypatch.delenv("ES_URL", raising=False)
    monkeypatch.delenv("ES_CLOUD_ID", raising=False)
    with pytest.raises(RuntimeError, match="No Elasticsearch configured"):
        es_client()
