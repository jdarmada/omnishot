import json

from fastapi.testclient import TestClient

from backend import app as app_module

client = TestClient(app_module.app)


def _write_manifest(entries: dict) -> None:
    app_module.CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    app_module.MANIFEST.write_text(json.dumps(entries))


def _manifest_entry(clip: str) -> dict:
    cid = f"{clip}__scene__000"
    return {
        "key": f"{clip}.mp4:1:1",
        "source": f"/library/{clip}.mp4",
        "chunk_ids": [cid],
        "chunk_paths": {cid: f"/chunks/{cid}.mp4"},
        "chunk_meta": {
            cid: {
                "clip_id": clip,
                "duration": 2.0,
                "start_sec": 0.0,
                "end_sec": 2.0,
                "uploaded_at": "2026-07-23",
                "strategy": "scene",
            }
        },
    }


def test_recent_empty_manifest():
    _write_manifest({})
    r = client.get("/api/recent")
    assert r.status_code == 200
    assert r.json() == {"hits": []}


def test_recent_returns_newest_first():
    _write_manifest({c + ".mp4": _manifest_entry(c) for c in ("old", "mid", "new")})
    r = client.get("/api/recent?k=2")
    assert r.status_code == 200
    hits = r.json()["hits"]
    assert [h["clip_id"] for h in hits] == ["new", "mid"]
    assert all(h["uploaded_at"] == "2026-07-23" for h in hits)


def test_recent_skips_entries_without_metadata():
    legacy = _manifest_entry("legacy")
    legacy.pop("chunk_meta")
    _write_manifest({"legacy.mp4": legacy, "here.mp4": _manifest_entry("here")})
    hits = client.get("/api/recent").json()["hits"]
    assert [h["clip_id"] for h in hits] == ["here"]
