import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.lib.index_elastic import VARIANTS, create_index, get_variant, index_name

client = TestClient(app_module.app)


def _entry(clip: str, n: int) -> dict:
    ids = [f"{clip}__scene__{i:03d}" for i in range(n)]
    return {
        "source": f"/library/{clip}.mp4",
        "chunk_ids": ids,
        "chunk_paths": {cid: f"/chunks/{cid}.mp4" for cid in ids},
        "chunk_meta": {
            cid: {
                "clip_id": clip, "start_sec": 0.0, "end_sec": 1.0,
                "duration": 1.0, "strategy": "scene", "uploaded_at": "2026-01-01",
            }
            for cid in ids
        },
    }


class FakeIndices:
    def __init__(self):
        self.created = []

    def exists(self, index):
        return False

    def create(self, index, mappings, settings):
        self.created.append((index, mappings, settings))

    def refresh(self, index):
        pass

    def stats(self, index, metric):
        return {"_all": {"primaries": {"docs": {"count": 3}, "store": {"size_in_bytes": 42}}}}


class FakeES:
    def __init__(self):
        self.indices = FakeIndices()


def test_variants_cover_the_four_index_types():
    assert [v.index_options["type"] for v in VARIANTS] == ["flat", "hnsw", "bbq_hnsw", "bbq_disk"]
    assert index_name("broll", "diskbbq") == "broll-diskbbq"
    with pytest.raises(KeyError):
        get_variant("nope")


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.id)
def test_create_index_uses_variant_options(variant):
    es = FakeES()
    create_index(es, "x", index_options=variant.index_options)
    _, mappings, settings = es.indices.created[0]
    assert mappings["properties"]["embedding"]["index_options"] == variant.index_options
    assert settings == {"number_of_shards": 1}


def test_unknown_index_is_rejected():
    r = client.post("/api/search", json={"query": "ski", "index": "bogus"})
    assert r.status_code == 400
    assert "diskbbq" in r.json()["detail"]


def test_status_reports_one_entry_per_index():
    indexes = client.get("/api/status").json()["indexes"]
    assert [i["id"] for i in indexes] == [v.id for v in VARIANTS]
    assert {"clips_done", "clips_total", "chunks_done", "chunks_total", "build_s", "size_bytes"} <= set(indexes[0])


def test_search_targets_the_selected_index(monkeypatch):
    seen = []
    monkeypatch.setattr(app_module, "jina", type("J", (), {"embed": lambda *a, **k: [[0.1]]})())
    monkeypatch.setattr(
        app_module, "knn_search", lambda es, index, *a, **k: seen.append(index) or []
    )
    r = client.post("/api/search", json={"query": "ski", "index": "bbq"})
    assert r.status_code == 200
    assert seen == [index_name(app_module.INDEX, "bbq")]


def test_sync_variant_indexes_new_clips_and_deletes_removed(monkeypatch):
    variant = get_variant("bbq")
    name = index_name(app_module.INDEX, "bbq")
    bulked, deleted = [], []
    monkeypatch.setattr(app_module, "es", FakeES())
    monkeypatch.setattr(app_module, "_embed_cache", {f"{c}__scene__00{i}": [1.0] for c in "ab" for i in range(2)})
    def fake_bulk(es, n, docs, chunk_size=100):
        bulked.append((n, [d.chunk_id for d in docs]))
        return len(docs)

    monkeypatch.setattr(app_module, "bulk_index", fake_bulk)
    monkeypatch.setattr(app_module, "delete_ids", lambda es, n, ids: deleted.append((n, list(ids))))
    snap = {"a.mp4": _entry("a", 2), "b.mp4": _entry("b", 2)}
    monkeypatch.setattr(app_module, "_snapshot", snap)
    indexed: dict = {}
    app_module._sync_variant(variant, snap, indexed)
    assert [b[0] for b in bulked] == [name, name]
    assert set(indexed) == {"a.mp4", "b.mp4"}
    st = app_module.variant_status["bbq"]
    assert (st["clips_done"], st["chunks_done"], st["state"], st["size_bytes"]) == (2, 4, "ready", 42)

    snap2 = {"a.mp4": snap["a.mp4"]}
    monkeypatch.setattr(app_module, "_snapshot", snap2)
    app_module._sync_variant(variant, snap2, indexed)
    assert deleted == [(name, ["b__scene__000", "b__scene__001"])]
    assert set(indexed) == {"a.mp4"}


def _prepare_indexer(monkeypatch, bulked, fail=None):
    monkeypatch.setattr(app_module, "es", FakeES())
    monkeypatch.setattr(app_module, "_embed_cache", {f"{c}__scene__00{i}": [1.0] for c in "abc" for i in range(2)})

    def fake_bulk(es, n, docs, chunk_size=100):
        if fail and n.endswith(f"-{fail}"):
            raise RuntimeError("cluster says no")
        bulked.append((n, sorted({d.chunk_id.split("__")[0] for d in docs}), chunk_size))
        return len(docs)

    monkeypatch.setattr(app_module, "bulk_index", fake_bulk)
    monkeypatch.setattr(app_module, "delete_ids", lambda *a: None)
    monkeypatch.setattr(app_module, "list_ids", lambda *a: set())
    monkeypatch.setattr(app_module, "_save_build_stats", lambda v: None)
    monkeypatch.setattr(app_module, "index_stats", lambda es, n: {})
    monkeypatch.setattr(app_module.time, "sleep", lambda s: None)  # the pause after an index error
    snap = {f"{c}.mp4": _entry(c, 2) for c in "abc"}
    monkeypatch.setattr(app_module, "_snapshot", snap)
    return snap, {v.id: {} for v in VARIANTS}


def test_sync_all_sends_each_finished_clip_to_the_four_indexes_before_the_next(monkeypatch):
    bulked: list = []
    snap, states = _prepare_indexer(monkeypatch, bulked)
    app_module._sync_all(states, snap)
    order = [(clip[0], n.split("-")[-1]) for n, clips, _ in bulked for clip in clips]
    assert order == [(c, v.id) for c in "abc" for v in VARIANTS]
    assert {size for *_, size in bulked} == {app_module.BULK_SIZE} == {100}
    assert all(set(done) == set(snap) for done in states.values())


def test_a_failing_index_does_not_stop_the_other_three(monkeypatch):
    bulked: list = []
    snap, states = _prepare_indexer(monkeypatch, bulked, fail="bbq")
    app_module._sync_all(states, snap)
    indexed_into = {n.split("-")[-1] for n, *_ in bulked}
    assert indexed_into == {"flat", "hnsw", "diskbbq"}
    assert states["bbq"] == {} and len(states["hnsw"]) == 3
    assert app_module.variant_status["bbq"]["state"].startswith("error")
    assert app_module.variant_status["hnsw"]["state"] == "ready"
