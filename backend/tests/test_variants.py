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
    assert [v.index_options["type"] for v in VARIANTS] == ["flat", "int8_hnsw", "bbq_hnsw", "bbq_disk"]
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
    assert bulked == [(name, ["a__scene__000", "a__scene__001", "b__scene__000", "b__scene__001"])]  # one full bulk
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


def test_sync_all_fills_each_bulk_across_clips_for_each_of_the_four_indexes(monkeypatch):
    bulked: list = []
    snap, states = _prepare_indexer(monkeypatch, bulked)
    app_module._sync_all(states, snap)
    assert [(n.split("-")[-1], clips) for n, clips, _ in bulked] == [(v.id, ["a", "b", "c"]) for v in VARIANTS]
    assert {size for *_, size in bulked} == {app_module.BULK_SIZE} == {100}
    assert all(set(done) == set(snap) for done in states.values())


def test_sync_all_without_index_only_prunes(monkeypatch):
    bulked: list = []
    snap, states = _prepare_indexer(monkeypatch, bulked)
    app_module._sync_all(states, snap, index=False)
    assert bulked == [] and all(done == {} for done in states.values())


def test_bulks_are_cut_at_bulk_size_across_clips(monkeypatch):
    sizes = []
    monkeypatch.setattr(app_module, "es", FakeES())
    monkeypatch.setattr(app_module, "BULK_SIZE", 4)
    snap = {f"{c}.mp4": _entry(c, 3) for c in "abc"}
    monkeypatch.setattr(app_module, "_snapshot", snap)
    monkeypatch.setattr(app_module, "_embed_cache", {cid: [1.0] for e in snap.values() for cid in e["chunk_ids"]})
    monkeypatch.setattr(
        app_module, "bulk_index", lambda es, n, docs, chunk_size=100: sizes.append(len(docs)) or len(docs)
    )
    monkeypatch.setattr(app_module, "_save_build_stats", lambda v: None)
    monkeypatch.setattr(app_module, "index_stats", lambda es, n: {})
    indexed: dict = {}
    assert app_module._index_pending(get_variant("flat"), snap, indexed) is True
    assert sizes == [4, 4, 1]
    assert all(len(ids) == 3 for ids in indexed.values())
    assert app_module._index_pending(get_variant("flat"), snap, indexed) is False  # nothing left


def test_a_partly_indexed_clip_only_sends_its_missing_chunks_and_counts_as_done_when_complete(monkeypatch):
    sent = []
    monkeypatch.setattr(app_module, "es", FakeES())
    snap = {"a.mp4": _entry("a", 3)}
    monkeypatch.setattr(app_module, "_snapshot", snap)
    monkeypatch.setattr(app_module, "_embed_cache", {cid: [1.0] for cid in snap["a.mp4"]["chunk_ids"]})
    def fake_bulk(es, n, docs, chunk_size=100):
        sent.append([d.chunk_id for d in docs])
        return len(docs)

    monkeypatch.setattr(app_module, "bulk_index", fake_bulk)
    monkeypatch.setattr(app_module, "_save_build_stats", lambda v: None)
    indexed = {"a.mp4": ("a__scene__000",)}
    variant = get_variant("flat")
    app_module._variant_progress(variant.id, snap, indexed)
    assert app_module.variant_status["flat"]["clips_done"] == 0  # one chunk of three is not a clip
    app_module._index_pending(variant, snap, indexed)
    assert sent == [["a__scene__001", "a__scene__002"]]
    assert app_module.variant_status["flat"]["clips_done"] == 1


def test_pruning_keeps_the_chunks_still_wanted_and_deletes_the_others(monkeypatch):
    deleted = []
    monkeypatch.setattr(app_module, "es", FakeES())
    monkeypatch.setattr(app_module, "delete_ids", lambda es, n, ids: deleted.append(list(ids)))
    snap = {"a.mp4": _entry("a", 2)}
    indexed = {"a.mp4": ("a__scene__000", "a__scene__001", "a__old"), "gone.mp4": ("g1",)}
    assert app_module._prune_variant(get_variant("flat"), snap, indexed) is True
    assert deleted == [["a__old"], ["g1"]]
    assert indexed == {"a.mp4": ("a__scene__000", "a__scene__001")}


def test_flush_rule_size_idle_and_max_age(monkeypatch):
    monkeypatch.setattr(app_module, "BULK_SIZE", 100)
    monkeypatch.setattr(app_module, "FLUSH_IDLE", 5.0)
    monkeypatch.setattr(app_module, "FLUSH_MAX_AGE", 30.0)
    due = app_module._flush_due
    assert not due(0, 0.0, None, 1000.0)  # nothing buffered
    assert not due(10, 99.0, 90.0, 100.0)  # recent, small
    assert due(100, 99.9, 99.0, 100.0)  # the size asks for it
    assert due(3, 94.0, 90.0, 100.0)  # nothing new for 5 s
    assert not due(3, 99.0, 90.0, 100.0)  # a chunk arrived a second ago…
    assert due(3, 99.0, 70.0, 100.0)  # …but the oldest has waited 30 s


class _Run:
    def __init__(self, name, key="k", generation=0):
        self.name, self.generation, self.clip = name, generation, f"/library/{name}"
        self.data = {"key": key}


def _chunk(cid):
    from types import SimpleNamespace

    return SimpleNamespace(
        chunk_id=cid, clip_id="a", path=f"/chunks/{cid}.mp4", start_sec=0.0, end_sec=1.0, duration=1.0, strategy="s"
    )


@pytest.fixture
def clean_stage(monkeypatch):
    manifest: dict = {}
    monkeypatch.setattr(app_module, "_manifest", manifest)
    monkeypatch.setattr(app_module, "_save_manifest", lambda m: None)
    monkeypatch.setattr(app_module, "_staged", [])
    monkeypatch.setattr(app_module, "_library_generation", 0)
    return manifest


def test_commit_staged_records_a_partial_clip_flagged_incomplete(clean_stage):
    run = _Run("a.mp4")
    for cid in ("a__0", "a__1"):
        app_module._stage_chunk(run, _chunk(cid))
    assert clean_stage == {}  # nothing reaches the manifest before a flush
    assert app_module._commit_staged() == 2
    entry = clean_stage["a.mp4"]
    assert entry["chunk_ids"] == ["a__0", "a__1"] and entry["incomplete"] is True
    assert entry["chunk_paths"]["a__1"] == "/chunks/a__1.mp4" and entry["chunk_meta"]["a__0"]["clip_id"] == "a"
    app_module._stage_chunk(run, _chunk("a__2"))
    assert app_module._commit_staged() == 1
    assert clean_stage["a.mp4"]["chunk_ids"] == ["a__0", "a__1", "a__2"]  # extended, not replaced


def test_commit_staged_ignores_known_chunks_old_generations_and_other_sources(clean_stage):
    clean_stage["a.mp4"] = {**_entry("a", 1), "key": "k"}
    clean_stage["a.mp4"]["chunk_ids"] = ["a__0"]
    clean_stage["a.mp4"]["chunk_paths"] = {"a__0": "/x"}
    app_module._stage_chunk(_Run("a.mp4"), _chunk("a__0"))  # already recorded
    app_module._stage_chunk(_Run("b.mp4", generation=-1), _chunk("b__0"))  # library switched meanwhile
    app_module._stage_chunk(_Run("a.mp4", key="other"), _chunk("a__9"))  # the source was replaced
    assert app_module._commit_staged() == 0
    assert list(clean_stage) == ["a.mp4"] and "incomplete" not in clean_stage["a.mp4"]


def test_a_recorded_clip_drops_its_staged_chunks(clean_stage):
    app_module._stage_chunk(_Run("a.mp4"), _chunk("a__0"))
    app_module._stage_chunk(_Run("b.mp4"), _chunk("b__0"))
    app_module._unstage("a.mp4")
    assert [r.name for r, _ in app_module._staged] == ["b.mp4"]


def test_a_failing_index_does_not_stop_the_other_three(monkeypatch):
    bulked: list = []
    snap, states = _prepare_indexer(monkeypatch, bulked, fail="bbq")
    app_module._sync_all(states, snap)
    indexed_into = {n.split("-")[-1] for n, *_ in bulked}
    assert indexed_into == {"flat", "hnsw", "diskbbq"}
    assert states["bbq"] == {} and len(states["hnsw"]) == 3
    assert app_module.variant_status["bbq"]["state"].startswith("error")
    assert app_module.variant_status["hnsw"]["state"] == "ready"

