import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.lib.index_elastic import VARIANTS, create_index, get_variant, index_name

client = TestClient(app_module.app)


@pytest.fixture(autouse=True)
def _fresh_text_vectors():
    """Query vectors are cached by text: a vector faked by one test must not leak into the next."""
    app_module._text_vec_cache.clear()
    yield
    app_module._text_vec_cache.clear()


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


def test_expected_chunks_estimates_the_clips_not_yet_seen():
    snap = {"a.mp4": _entry("a", 10), "b.mp4": _entry("b", 20), "c.mp4": {**_entry("c", 3), "incomplete": True}}
    assert app_module._expected_chunks(snap, 3) == 33  # everything is known
    assert app_module._expected_chunks(snap, 7) == 33 + 4 * 15  # 4 unseen clips at the complete clips' average
    assert app_module._expected_chunks({}, 5) == 0  # nothing to extrapolate from
    assert app_module._expected_chunks({"c.mp4": snap["c.mp4"]}, 5) == 3  # only partial clips: no estimate


class _Reply:
    def __init__(self, status_code):
        self.status_code = status_code


def _source_link_setup(monkeypatch, stem, replies):
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(params["url"])
        reply = replies[len(calls) - 1] if len(calls) <= len(replies) else replies[-1]
        if isinstance(reply, Exception):
            raise reply
        return _Reply(reply)

    cid = f"{stem}__003__01"
    entry = _entry(stem, 1)
    entry["chunk_meta"] = {cid: {**next(iter(entry["chunk_meta"].values())), "start_sec": 12.7}}
    monkeypatch.setattr(app_module.requests, "get", fake_get)
    monkeypatch.setattr(app_module, "_youtube_known", {})
    monkeypatch.setattr(app_module, "_chunk_lookup", {cid: (f"/chunks/{cid}.mp4", f"/library/sports/{stem}.mp4")})
    monkeypatch.setattr(app_module, "_snapshot", {f"sports/{stem}.mp4": entry})
    return cid, calls


def test_source_link_opens_a_live_youtube_video_at_the_chunk_start(monkeypatch):
    cid, calls = _source_link_setup(monkeypatch, "pzynLgMWqKI", [200])
    assert client.get(f"/api/source_link/{cid}").json() == {"url": "https://www.youtube.com/watch?v=pzynLgMWqKI&t=12s"}
    assert calls == ["https://www.youtube.com/watch?v=pzynLgMWqKI"]  # nothing but the id leaves the machine
    client.get(f"/api/source_link/{cid}")
    assert len(calls) == 1  # a definite answer is remembered


@pytest.mark.parametrize("status", [404, 400])
def test_source_link_is_null_when_youtube_no_longer_has_the_video(monkeypatch, status):
    cid, _ = _source_link_setup(monkeypatch, "pzynLgMWqKI", [status])
    assert client.get(f"/api/source_link/{cid}").json() == {"url": None}


def test_source_link_still_links_a_video_that_only_forbids_embedding(monkeypatch):
    cid, _ = _source_link_setup(monkeypatch, "pzynLgMWqKI", [401])
    assert client.get(f"/api/source_link/{cid}").json()["url"].startswith("https://www.youtube.com/watch?v=")


def test_source_link_skips_files_that_are_not_named_like_a_youtube_id(monkeypatch):
    cid, calls = _source_link_setup(monkeypatch, "holiday_2019", [200])
    assert client.get(f"/api/source_link/{cid}").json() == {"url": None}
    assert calls == []  # no request at all


def test_source_link_falls_back_when_youtube_cannot_be_reached_and_asks_again_later(monkeypatch):
    import requests

    cid, calls = _source_link_setup(monkeypatch, "pzynLgMWqKI", [requests.ConnectionError(), 200])
    assert client.get(f"/api/source_link/{cid}").json() == {"url": None}
    assert client.get(f"/api/source_link/{cid}").json()["url"].endswith("&t=12s")  # the failure was not cached
    assert len(calls) == 2


class _SearchES:
    def __init__(self, n_hits):
        self.hits = [
            {"_index": "broll-flat", "_id": f"c{i}", "_score": 1.0 - i / 100,
             "_source": {"chunk_id": f"c{i}", "clip_id": "x"}}
            for i in range(n_hits)
        ]
        self.sent = None

    def search(self, **kwargs):
        self.sent = kwargs
        total = {"value": len(self.hits)}
        return {"took": 3, "timed_out": False, "hits": {"total": total, "max_score": 1.0, "hits": self.hits}}


def test_knn_trace_abbreviates_the_vector_and_cuts_the_hits():
    from backend.lib.index_elastic import knn_search

    es_ = _SearchES(25)
    trace: dict = {}
    hits = knn_search(es_, "broll-flat", [0.1234567] * 1024, k=200, num_candidates=400, trace=trace)
    assert len(hits) == 25 and "embedding" not in hits[0]
    assert es_.sent["knn"]["query_vector"] == [0.1234567] * 1024  # what is really sent is whole
    shown = trace["request"]["knn"]["query_vector"]
    assert shown[:6] == [0.12346] * 6 and shown[6] == "… 1018 more values"
    assert (trace["request"]["knn"]["k"], trace["request"]["knn"]["num_candidates"]) == (200, 400)
    assert trace["response"]["took"] == 3 and len(trace["response"]["hits"]["hits"]) == 10
    assert trace["response"]["omitted_hits"] == 15


def test_search_looks_deep_and_returns_a_debug_trace(monkeypatch):
    es_ = _SearchES(0)
    es_.hits = [
        {"_index": "i", "_id": f"c{i}", "_score": 1.0 - i / 100,
         "_source": {"chunk_id": f"c{i}", "clip_id": f"clip{i % 7}", "start_sec": i, "end_sec": i + 1, "duration": 1.0}}
        for i in range(60)
    ]
    monkeypatch.setattr(app_module, "es", es_)
    monkeypatch.setattr(app_module, "jina", type("J", (), {"embed": lambda *a, **k: [[0.5] * 1024]})())
    r = client.post("/api/search", json={"query": "ski", "index": "bbq"}).json()
    assert es_.sent["knn"]["k"] == app_module.SEARCH_DEPTH == 200 and es_.sent["knn"]["num_candidates"] == 400
    assert len(r["hits"]) == 7  # one card per clip among the chunks found
    d = r["debug"]
    assert (d["chunks_found"], d["clips_shown"], d["index"]) == (60, 7, "broll-bbq")
    assert d["query"]["text"] == "ski" and d["query"]["embedding"]["task"] == "retrieval.query"
    assert d["elasticsearch"]["request"]["knn"]["query_vector"][-1].startswith("…")
    assert len(d["elasticsearch"]["response"]["hits"]["hits"]) == 10


def test_a_long_result_list_is_capped_at_max_cards(monkeypatch):
    hits = [{"chunk_id": f"c{i}", "clip_id": f"clip{i}", "_score": 1.0, "start_sec": 0, "end_sec": 1, "duration": 1.0}
            for i in range(80)]
    assert len(app_module._hits_payload(hits)) == app_module.MAX_CARDS == 30


def test_a_repeated_text_query_reuses_its_vector_instead_of_calling_jina_again(monkeypatch):
    calls = []

    def embed(inputs, **kwargs):
        calls.append(inputs)
        return [[0.1] * 1024]

    monkeypatch.setattr(app_module, "jina", type("J", (), {"embed": staticmethod(embed)})())
    monkeypatch.setattr(app_module, "_text_vec_cache", app_module.OrderedDict())
    monkeypatch.setattr(app_module, "es", _SearchES(0))
    first = client.post("/api/search", json={"query": "ski", "index": "bbq"}).json()
    again = client.post("/api/search", json={"query": "ski", "index": "hnsw"}).json()  # another index, same vector
    client.post("/api/search", json={"query": "snow", "index": "bbq"})
    assert calls == [["ski"], ["snow"]]
    assert first["debug"]["query"]["embedding"]["from_cache"] is False
    assert again["debug"]["query"]["embedding"]["from_cache"] is True and again["embed_ms"] < 5


def test_the_text_vector_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(app_module, "_TEXT_VEC_MAX", 2)
    monkeypatch.setattr(app_module, "_text_vec_cache", app_module.OrderedDict())
    monkeypatch.setattr(app_module, "jina", type("J", (), {"embed": staticmethod(lambda i, **k: [[0.0]])})())
    for word in ("a", "b", "c"):
        app_module._embed_query_text(word)
    assert list(app_module._text_vec_cache) == ["b", "c"]


def _chunk_hits(clips, per_clip):
    return [
        {"_index": "i", "_id": f"{c}__{j}", "_score": 1.0,
         "_source": {"chunk_id": f"{c}__{j}", "clip_id": c, "start_sec": j, "end_sec": j + 1, "duration": 1.0}}
        for c in clips for j in range(per_clip)
    ]


def test_next_results_exclude_the_clips_already_fetched_while_the_graph_is_searched(monkeypatch):
    es_ = _SearchES(0)
    es_.hits = _chunk_hits(["c", "d", "e"], 2)
    monkeypatch.setattr(app_module, "es", es_)
    monkeypatch.setitem(app_module._qvec_cache, "q1", [0.5] * 1024)
    r = client.post("/api/search_more", json={"qid": "q1", "clip_ids": ["a", "b"], "index": "bbq"}).json()
    assert es_.sent["knn"]["filter"] == {"bool": {"must_not": [{"terms": {"clip_id": ["a", "b"]}}]}}
    assert es_.sent["knn"]["query_vector"] == [0.5] * 1024  # the vector cached with the query: no embedding
    assert [h["clip_id"] for h in r["hits"]] == ["c", "d", "e"]
    assert r["has_more"] is False  # fewer chunks than the depth: the end of the list
    assert r["debug"]["query"]["excluded_clips"] == 2


def test_next_results_say_when_more_may_exist_and_when_the_query_expired(monkeypatch):
    es_ = _SearchES(0)
    es_.hits = _chunk_hits([f"c{i}" for i in range(4)], 1)
    monkeypatch.setattr(app_module, "es", es_)
    monkeypatch.setattr(app_module, "SEARCH_DEPTH", 4)
    monkeypatch.setitem(app_module._qvec_cache, "q1", [0.5])
    assert client.post("/api/search_more", json={"qid": "q1", "clip_ids": []}).json()["has_more"] is True
    assert client.post("/api/search_more", json={"qid": "gone", "clip_ids": []}).status_code == 410


def test_filters_combine_in_the_knn_clause():
    from backend.lib.index_elastic import knn_search

    es_ = _SearchES(0)
    knn_search(es_, "i", [0.1], filter_clauses=[{"term": {"clip_id": "a"}}], must_not_clauses=[{"term": {"x": 1}}])
    expected = {"filter": [{"term": {"clip_id": "a"}}], "must_not": [{"term": {"x": 1}}]}
    assert es_.sent["knn"]["filter"] == {"bool": expected}
