from fastapi.testclient import TestClient

from backend import app as app_module
from backend.lib.sizing import measured_ram_bytes, project_measured, theoretical

client = TestClient(app_module.app)


def test_theory_matches_documented_example():
    # ES docs: 1M float vectors, 1024-d, hnsw m=16 → 4,160,000,000 bytes RAM
    assert theoretical("hnsw", 1_000_000, 1024)["ram"] == 4_160_000_000


def test_quantized_indexes_need_less_ram_than_float():
    n = 1_000_000
    ram = {t: theoretical(t, n)["ram"] for t in ("flat", "hnsw", "bbq_hnsw", "bbq_disk")}
    assert ram["bbq_hnsw"] < ram["hnsw"] / 10
    assert ram["bbq_disk"] < ram["bbq_hnsw"] * 3
    assert theoretical("bbq_hnsw", n)["disk"] > theoretical("hnsw", n)["disk"]  # raw vectors kept


def test_int8_sits_between_float_and_binary_quantization():
    n = 1_000_000
    int8, flat, bbq = (theoretical(t, n) for t in ("int8_hnsw", "hnsw", "bbq_hnsw"))
    assert bbq["ram"] < int8["ram"] < flat["ram"]
    assert int8["disk"] > flat["disk"]  # raw vectors kept next to the int8 copy


def test_measured_ram_picks_the_files_kept_in_cache():
    off_heap = {"total_vec_size_bytes": 100, "total_veb_size_bytes": 5, "total_vex_size_bytes": 7}
    assert measured_ram_bytes("hnsw", off_heap) == 107
    assert measured_ram_bytes("bbq_hnsw", off_heap) == 12
    assert measured_ram_bytes("flat", None) is None
    assert measured_ram_bytes("int8_hnsw", {"total_veq_size_bytes": 30, "total_vex_size_bytes": 7}) == 37


def test_projection_scales_linearly():
    p = project_measured((1000, 2000), docs=10, store_bytes=1000, ram_bytes=500, build_s=2.0, built_chunks=10)
    assert p[1000] == {"disk": 100_000, "ram": 50_000, "build_s": 200.0}
    assert p[2000]["disk"] == 200_000


def test_projection_without_data_is_none():
    p = project_measured((1000,), docs=None, store_bytes=None, ram_bytes=None, build_s=0.0, built_chunks=0)
    assert p[1000] == {"disk": None, "ram": None, "build_s": None}


def test_stats_endpoint_shape(monkeypatch):
    monkeypatch.setattr(app_module, "index_stats", lambda es, name: {"docs": 4, "size_bytes": 400, "off_heap": None})
    monkeypatch.setattr(app_module, "_jvm_heap", lambda: None)
    body = client.get("/api/stats").json()
    assert body["sizes"] == [1_000_000, 10_000_000, 100_000_000]
    assert [i["id"] for i in body["indexes"]] == ["flat", "hnsw", "bbq", "diskbbq"]
    first = body["indexes"][0]
    assert first["measured"]["1000000"]["disk"] == 100_000_000
    assert first["theory"]["1000000"]["ram"] == 4_096_000_000


def test_compare_reports_recall_against_flat(monkeypatch):
    def hit(cid, clip):
        return {"chunk_id": cid, "clip_id": clip, "start_sec": 0.0, "end_sec": 1.0, "duration": 1.0, "_score": 1.0}

    exact = [hit("a", "A"), hit("b", "B")]
    approx = [hit("a", "A"), hit("c", "C")]
    monkeypatch.setattr(app_module, "jina", type("J", (), {"embed": lambda *a, **k: [[0.1]]})())
    monkeypatch.setattr(
        app_module, "knn_search", lambda es, index, *a, **k: exact if index.endswith("-flat") else approx
    )
    body = client.post("/api/compare", json={"query": "ski", "k": 2}).json()
    by_id = {i["id"]: i for i in body["indexes"]}
    assert by_id["flat"]["recall"] == 1.0
    assert by_id["hnsw"]["recall"] == 0.5
    assert by_id["hnsw"]["chunk_ids"] == ["a", "c"]


def test_compare_needs_exactly_one_input():
    assert client.post("/api/compare", json={}).status_code == 400
    assert client.post("/api/compare", json={"query": "x", "image_b64": "y"}).status_code == 400
