"""
omnishot — folder-watch b-roll search.

Links one library folder on disk. Videos added there are indexed; files
removed from the folder leave the search corpus. Chunks stay in CHUNKS_DIR.

Usage:
    uvicorn backend.app:app --reload --port 8001

Env:
    WATCH_DIR   initial library folder   (default: ./clips)
    CHUNKS_DIR  where chunk files go     (default: ./chunks)
    JINA_API_KEY, ES_URL, ES_API_KEY     as usual (.env)
"""
from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from elasticsearch import NotFoundError
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.chunk_video import CHUNKING_VERSION, chunk_video  # noqa: E402
from lib.embed_jina import EmbedConfig, JinaClient  # noqa: E402
from lib.index_elastic import (  # noqa: E402
    ChunkDoc,
    bulk_index,
    create_index,
    es_client,
    knn_search,
)
from lib.ingest_logging import window_description, window_summary  # noqa: E402
from lib.video_proxy import make_video_input  # noqa: E402

load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s"
)
logger = logging.getLogger("omnishot")
logger.setLevel(os.environ.get("OMNISHOT_LOG_LEVEL", "INFO").upper())

CHUNKS_DIR = Path(os.environ.get("CHUNKS_DIR", "./chunks")).resolve()
INDEX = os.environ.get("BROLL_INDEX", "broll")
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
MANIFEST = CHUNKS_DIR / ".manifest.json"
LIBRARY_CFG = CHUNKS_DIR / ".library.json"
SCAN_EVERY = 4.0
FRONTEND_DIST = ROOT / "frontend" / "dist"
DEFAULT_LIBRARY = Path(os.environ.get("WATCH_DIR", "./clips")).resolve()

@asynccontextmanager
async def lifespan(_: FastAPI):
    # OMNISHOT_DISABLE_WATCHER=1 lets tests import and exercise the API
    # without a live Elasticsearch or background ingest.
    if os.environ.get("OMNISHOT_DISABLE_WATCHER") != "1":
        threading.Thread(target=watcher, daemon=True).start()
    yield


app = FastAPI(title="omnishot", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8001",
        "http://127.0.0.1:8001",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

es = es_client()
jina = JinaClient()
_cfg = EmbedConfig()

_lib_lock = threading.Lock()
_watch_dir = DEFAULT_LIBRARY
_library_generation = 0  # bumped when library path changes → watcher resets

status = {
    "clips": 0,
    "chunks": 0,
    "state": "starting",
    "current": None,
    "queue_done": 0,
    "queue_total": 0,
}
events: list[dict] = []

# Recent query vectors, so expanding a result's sibling scenes doesn't
# re-pay the embedding API. Keyed by a short id returned with each search.
_QVEC_CACHE_MAX = 64
_qvec_cache: OrderedDict[str, list[float]] = OrderedDict()


def _remember_qvec(vec: list[float]) -> str:
    qid = uuid.uuid4().hex[:12]
    _qvec_cache[qid] = vec
    while len(_qvec_cache) > _QVEC_CACHE_MAX:
        _qvec_cache.popitem(last=False)
    return qid


def log_event(msg: str) -> None:
    events.append({"t": time.strftime("%H:%M:%S"), "msg": msg})
    del events[:-8]


def _load_library_path() -> Path:
    if LIBRARY_CFG.exists():
        try:
            raw = json.loads(LIBRARY_CFG.read_text()).get("path")
            if raw:
                return Path(raw).expanduser().resolve()
        except Exception:
            pass
    return DEFAULT_LIBRARY


def _save_library_path(path: Path) -> None:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    LIBRARY_CFG.write_text(json.dumps({"path": str(path)}))


def _load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {}


def _save_manifest(m: dict) -> None:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m))


def _clip_key(p: Path) -> str:
    st = p.stat()
    return f"{p.name}:{st.st_size}:{st.st_mtime_ns}"


# ---------------------------------------------------------------------------
# Embed cache — chunk_id → vector. Lets a library re-index into a different
# Elasticsearch deployment (local ↔ cloud ↔ serverless) without re-paying
# the embedding API.
# ---------------------------------------------------------------------------

EMBED_CACHE = CHUNKS_DIR / ".embed_cache.json"
_embed_cache: dict[str, list[float]] = {}


def _load_embed_cache() -> None:
    global _embed_cache
    if EMBED_CACHE.exists():
        try:
            _embed_cache = json.loads(EMBED_CACHE.read_text())
        except Exception:
            _embed_cache = {}


def _save_embed_cache() -> None:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    EMBED_CACHE.write_text(json.dumps(_embed_cache))


def _watch_key(p: Path, watch_dir: Path) -> str:
    try:
        return str(p.resolve().relative_to(watch_dir))
    except ValueError:
        return p.name


def _clear_corpus(manifest: dict) -> None:
    """Remove every indexed clip and its chunk files (used when switching libraries)."""
    for name in list(manifest.keys()):
        _remove_clip(name, manifest, quiet=True)
    _save_manifest({})
    try:
        if es.indices.exists(index=INDEX):
            es.delete_by_query(
                index=INDEX,
                query={"match_all": {}},
                refresh=True,
                conflicts="proceed",
            )
    except Exception as e:
        logger.warning("index clear: %s", e)


def _ingest_clip(clip: Path, watch_dir: Path, manifest: dict) -> None:
    status.update(state="processing", current=clip.name)
    chunks = chunk_video(clip, CHUNKS_DIR)
    docs = []
    cache_dirty = False
    for c in chunks:
        description = window_description(c)
        vec = _embed_cache.get(c.chunk_id)
        if vec is None:
            try:
                inp = make_video_input(c.path)
                logger.debug("%s · %s · proxy ready", clip.name, description)
                [vec] = jina.embed([inp], task="retrieval.passage", config=_cfg)
                logger.debug("%s · %s · embedding ready", clip.name, description)
                _embed_cache[c.chunk_id] = vec
                cache_dirty = True
            except Exception as e:
                logger.warning("%s · %s · embedding failed · retry pending: %s", clip.name, description, e)
                continue
        else:
            logger.debug("%s · %s · embedding cached", clip.name, description)
        docs.append(
            ChunkDoc(
                chunk_id=c.chunk_id,
                clip_id=c.clip_id,
                path=str(c.path),
                start_sec=c.start_sec,
                end_sec=c.end_sec,
                duration=c.duration,
                strategy=c.strategy,
                uploaded_at=time.strftime("%Y-%m-%d"),
                uploader="library",
                tags=[],
                transcript=None,
                embedding=vec,
            )
        )
    if cache_dirty:
        _save_embed_cache()
    if not docs or len(docs) != len(chunks):
        logger.warning("%s: incomplete embeddings; leaving clip queued for retry", clip.name)
        return
    key = _watch_key(clip, watch_dir)
    # Track all candidate IDs before the request: a failed bulk can still commit some documents.
    manifest[key] = {
        "key": _clip_key(clip),
        "chunking_version": f"{CHUNKING_VERSION}:pending",
        "source": str(clip),
        "chunk_ids": [d.chunk_id for d in docs],
        "chunk_paths": {d.chunk_id: d.path for d in docs},
    }
    _save_manifest(manifest)
    if bulk_index(es, INDEX, docs) != len(docs):
        logger.warning("%s: incomplete indexing; leaving clip queued for retry", clip.name)
        return
    es.indices.refresh(index=INDEX)
    manifest[key] = {
        "key": _clip_key(clip),
        "chunking_version": CHUNKING_VERSION,
        "source": str(clip),
        "chunk_ids": [d.chunk_id for d in docs],
        "chunk_paths": {d.chunk_id: d.path for d in docs},
    }
    _save_manifest(manifest)
    for c in chunks:
        logger.debug("%s · %s · indexed", clip.name, window_description(c))
    summary = f"{key} → {window_summary(chunks)} · searchable"
    log_event(summary)
    logger.info("%s", summary)


def _remove_clip(name: str, manifest: dict, quiet: bool = False) -> None:
    entry = manifest.get(name)
    if not entry:
        return
    cache_dirty = False
    for cid in entry["chunk_ids"]:
        try:
            es.delete(index=INDEX, id=cid)
        except NotFoundError:
            pass
        p = Path(entry["chunk_paths"].get(cid, ""))
        if p.exists() and CHUNKS_DIR in p.resolve().parents:
            p.unlink(missing_ok=True)
        # A removed or changed clip invalidates its cached embeddings
        # (chunk ids repeat when the same filename is re-ingested).
        if cid in _embed_cache:
            del _embed_cache[cid]
            cache_dirty = True
    if cache_dirty:
        _save_embed_cache()
    manifest.pop(name, None)
    try:
        es.indices.refresh(index=INDEX)
    except Exception:
        pass
    _save_manifest(manifest)
    if not quiet:
        log_event(f"{name} removed from the index")
        logger.info("%s: removed from index", name)


def _refresh_status(manifest: dict) -> None:
    status["clips"] = len(manifest)
    status["chunks"] = sum(len(e["chunk_ids"]) for e in manifest.values())


def set_library(path: Path, *, clear: bool = True) -> Path:
    """Retarget the watcher to a new library folder."""
    global _watch_dir, _library_generation
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Folder does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")

    with _lib_lock:
        if path == _watch_dir:
            return _watch_dir
        old = _watch_dir
        if clear:
            _clear_corpus(_load_manifest())
        _watch_dir = path
        _library_generation += 1
        _save_library_path(path)
        status.update(clips=0, chunks=0, state="switching", current=None)
        log_event(f"library → {path}")
        logger.info("library changed: %s → %s", old, path)
        return _watch_dir


def _reconcile_manifest(manifest: dict) -> None:
    """Re-queue clips whose chunks aren't in the connected index.

    Keeps the local manifest honest when ES_URL points at a different
    deployment (local ↔ cloud ↔ serverless): missing clips re-index
    automatically, using cached embeddings.
    """
    # Remove legacy windows before reconciliation can discard their document IDs.
    for name in list(manifest):
        if manifest[name].get("chunking_version") != CHUNKING_VERSION:
            _remove_clip(name, manifest, quiet=True)
    all_ids = [cid for e in manifest.values() for cid in e["chunk_ids"]]
    if not all_ids:
        return
    found: set[str] = set()
    for i in range(0, len(all_ids), 5000):
        batch = all_ids[i : i + 5000]
        res = es.search(
            index=INDEX,
            query={"ids": {"values": batch}},
            size=len(batch),
            source=False,
        )
        found.update(h["_id"] for h in res["hits"]["hits"])
    stale = [
        name
        for name, e in manifest.items()
        if not set(e["chunk_ids"]) <= found
    ]
    for name in stale:
        manifest.pop(name, None)
    if stale:
        _save_manifest(manifest)
        log_event(f"{len(stale)} clips queued for indexing on this deployment")
        logger.info("reconcile: %d clips not in index, will re-ingest", len(stale))


def _backfill_embed_cache(manifest: dict) -> None:
    """Copy embeddings already in the index into the local cache, so a later
    deployment switch can re-index without calling the embedding API."""
    missing = [
        cid
        for e in manifest.values()
        for cid in e["chunk_ids"]
        if cid not in _embed_cache
    ]
    if not missing:
        return
    added = 0
    for i in range(0, len(missing), 500):
        batch = missing[i : i + 500]
        res = es.mget(index=INDEX, ids=batch, source_includes=["embedding"])
        for doc in res["docs"]:
            if doc.get("found") and "embedding" in doc.get("_source", {}):
                _embed_cache[doc["_id"]] = doc["_source"]["embedding"]
                added += 1
    if added:
        _save_embed_cache()
        logger.info("embed cache backfilled with %d vectors from the index", added)


def watcher() -> None:
    global _watch_dir
    _load_embed_cache()
    # Wait for Elasticsearch rather than dying if it isn't up yet.
    while True:
        try:
            create_index(es, INDEX, dims=1024)
            break
        except Exception as e:
            status.update(state="waiting for elasticsearch", current=None)
            logger.warning("elasticsearch not ready (%s); retrying in 5s", e)
            time.sleep(5)
    with _lib_lock:
        _watch_dir = _load_library_path()
        if _watch_dir == DEFAULT_LIBRARY:
            _watch_dir.mkdir(parents=True, exist_ok=True)
        _save_library_path(_watch_dir)

    generation = -1
    manifest: dict = {}
    pending_sizes: dict[str, int] = {}
    watch_dir = _watch_dir

    while True:
        try:
            with _lib_lock:
                current_gen = _library_generation
                watch_dir = _watch_dir

            if current_gen != generation:
                generation = current_gen
                pending_sizes = {}
                manifest = _load_manifest()
                try:
                    _reconcile_manifest(manifest)
                    _backfill_embed_cache(manifest)
                except Exception as e:
                    logger.warning("manifest reconcile failed: %s", e)
                _refresh_status(manifest)
                status.update(state="watching", current=None)

            if not watch_dir.is_dir():
                status.update(state=f"error: library missing ({watch_dir})", current=None)
                time.sleep(SCAN_EVERY)
                continue

            on_disk = {
                _watch_key(p, watch_dir): p
                for p in watch_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS
            }

            for name in [n for n in manifest if n not in on_disk]:
                _remove_clip(name, manifest)

            # Collect the full queue first so progress totals are known.
            to_ingest: list[tuple[str, Path]] = []
            for name, p in on_disk.items():
                known = manifest.get(name)
                if (known and known["key"] == _clip_key(p)
                        and known.get("chunking_version") == CHUNKING_VERSION):
                    continue
                size = p.stat().st_size
                if pending_sizes.get(name) != size:
                    pending_sizes[name] = size
                    continue
                del pending_sizes[name]
                to_ingest.append((name, p))

            for i, (name, p) in enumerate(to_ingest):
                if name in manifest:
                    _remove_clip(name, manifest)
                status.update(queue_done=i, queue_total=len(to_ingest))
                _ingest_clip(p, watch_dir, manifest)
                _refresh_status(manifest)

            _refresh_status(manifest)
            status.update(state="watching", current=None, queue_done=0, queue_total=0)
        except Exception as e:
            logger.error("watcher error: %s", e)
            status.update(state=f"error: {e}", current=None)
        time.sleep(SCAN_EVERY)


class SearchRequest(BaseModel):
    query: str
    k: int = 9


class ImageSearchRequest(BaseModel):
    image_b64: str
    k: int = 9


class LibraryRequest(BaseModel):
    path: str


@app.get("/api/health")
async def health():
    es_ok = False
    deployment = None
    try:
        info = es.info()
        es_ok = True
        version = info.get("version", {})
        # build_flavor is "serverless" on Serverless, "default" otherwise
        deployment = {
            "flavor": version.get("build_flavor"),
            "version": version.get("number"),
            "cluster": info.get("cluster_name"),
        }
    except Exception:
        pass
    return {
        "status": "ok",
        "elasticsearch": es_ok,
        "index": INDEX,
        "deployment": deployment,
    }


@app.get("/api/status")
async def api_status():
    with _lib_lock:
        watch = str(_watch_dir)
    return {
        **status,
        "watch_dir": watch,
        "events": list(reversed(events)),
    }


@app.get("/api/recent")
async def recent(k: int = 9):
    """Most recently indexed clips (manifest preserves ingest order)."""
    manifest = _load_manifest()
    entries = [e for e in manifest.values() if e.get("chunk_ids")]
    entries = entries[-k:][::-1]
    ids = [e["chunk_ids"][0] for e in entries]
    if not ids:
        return {"hits": []}
    try:
        res = es.mget(index=INDEX, ids=ids, source_excludes=["embedding"])
    except Exception as e:
        raise HTTPException(500, f"Recent lookup failed: {e}") from e
    hits = []
    for doc in res["docs"]:
        if not doc.get("found"):
            continue
        src = doc["_source"]
        hits.append(
            {
                "chunk_id": src["chunk_id"],
                "clip_id": src["clip_id"],
                "score": 0.0,
                "duration": src["duration"],
                "start_sec": src["start_sec"],
                "end_sec": src["end_sec"],
                "uploaded_at": src.get("uploaded_at"),
            }
        )
    return {"hits": hits}


@app.get("/api/pick-folder")
async def pick_folder():
    """Open a native OS folder dialog (server machine) and return the path."""
    system = platform.system()
    try:
        if system == "Darwin":
            r = subprocess.run(
                ["osascript", "-e", "POSIX path of (choose folder)"],
                capture_output=True,
                text=True,
            )
            path = r.stdout.strip().rstrip("/")
        elif system == "Linux":
            path = ""
            for cmd in [
                ["zenity", "--file-selection", "--directory", "--title=Choose library folder"],
                ["kdialog", "--getexistingdirectory", "."],
            ]:
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode == 0:
                    path = r.stdout.strip()
                    break
            if not path:
                raise HTTPException(
                    400, "No folder picker found (install zenity or kdialog)"
                )
        elif system == "Windows":
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms;"
                "$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
                "if($d.ShowDialog() -eq 'OK'){$d.SelectedPath}"
            )
            r = subprocess.run(
                ["powershell", "-Command", ps], capture_output=True, text=True
            )
            path = r.stdout.strip()
        else:
            raise HTTPException(400, f"Unsupported platform: {system}")
    except FileNotFoundError as e:
        raise HTTPException(400, f"Dialog tool not found: {e}") from e

    if not path:
        raise HTTPException(400, "No folder selected")
    return {"path": path}


@app.post("/api/library")
async def set_library_api(req: LibraryRequest):
    """Point the watcher at a library folder. Clears the previous corpus."""
    try:
        path = set_library(Path(req.path), clear=True)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except NotADirectoryError as e:
        raise HTTPException(400, str(e)) from e
    return {"watch_dir": str(path), "cleared": True}


@app.post("/api/library/pick")
async def pick_and_set_library():
    """Native folder picker, then retarget the library in one step."""
    picked = await pick_folder()
    return await set_library_api(LibraryRequest(path=picked["path"]))


def _chunk_payload(h: dict) -> dict:
    return {
        "chunk_id": h["chunk_id"],
        "clip_id": h["clip_id"],
        "score": h.get("_score") or 0.0,
        "duration": h["duration"],
        "start_sec": h["start_sec"],
        "end_sec": h["end_sec"],
        "uploaded_at": h.get("uploaded_at"),
    }


def _hits_payload(hits, exclude_id: str | None = None, k: int = 9):
    """One card per clip (best chunk first), counting matched sibling scenes."""
    out: list[dict] = []
    cards_by_clip: dict[str, dict] = {}
    for h in hits:
        if h["chunk_id"] == exclude_id:
            continue
        clip_id = h["clip_id"]
        card = cards_by_clip.get(clip_id)
        if card is None:
            card = {**_chunk_payload(h), "more_matches": 0}
            cards_by_clip[clip_id] = card
            out.append(card)
        else:
            # A lower-ranked scene from a clip we already show.
            card["more_matches"] += 1
    return out[:k]


@app.post("/api/similar/{chunk_id}")
async def similar(chunk_id: str):
    try:
        doc = es.get(index=INDEX, id=chunk_id, source_includes=["embedding"])
        vec = doc["_source"]["embedding"]
        t0 = time.perf_counter()
        hits = knn_search(es, INDEX, vec, k=50, num_candidates=100)
        search_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        raise HTTPException(500, f"Similar search failed: {e}") from e
    return {
        "hits": _hits_payload(hits, exclude_id=chunk_id),
        "embed_ms": 0.0,
        "search_ms": search_ms,
        "qid": _remember_qvec(vec),
    }


@app.post("/api/search_image")
async def search_image(req: ImageSearchRequest):
    try:
        t0 = time.perf_counter()
        [qv] = jina.embed(
            [{"image": req.image_b64}], task="retrieval.query", config=_cfg
        )
        embed_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        hits = knn_search(es, INDEX, qv, k=50, num_candidates=100)
        search_ms = (time.perf_counter() - t1) * 1000
    except Exception as e:
        raise HTTPException(500, f"Image search failed: {e}") from e
    return {
        "hits": _hits_payload(hits, k=req.k),
        "embed_ms": embed_ms,
        "search_ms": search_ms,
        "qid": _remember_qvec(qv),
    }


@app.post("/api/search")
async def search(req: SearchRequest):
    try:
        t0 = time.perf_counter()
        [qv] = jina.embed([req.query], task="retrieval.query", config=_cfg)
        embed_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        hits = knn_search(es, INDEX, qv, k=50, num_candidates=100)
        search_ms = (time.perf_counter() - t1) * 1000
    except Exception as e:
        raise HTTPException(500, f"Search failed: {e}") from e
    return {
        "hits": _hits_payload(hits, k=req.k),
        "embed_ms": embed_ms,
        "search_ms": search_ms,
        "qid": _remember_qvec(qv),
    }


class ClipMatchesRequest(BaseModel):
    qid: str
    clip_id: str
    # typing.Optional (not `str | None`): Pydantic evaluates annotations at
    # runtime and PEP 604 unions don't eval on Python 3.9.
    exclude_chunk: Optional[str] = None  # noqa: UP045
    k: int = 12


@app.post("/api/clip_matches")
async def clip_matches(req: ClipMatchesRequest):
    """All scenes of one clip that match the original query, ranked.

    Uses the cached query vector, so expanding costs a filtered kNN only —
    no embedding API call.
    """
    vec = _qvec_cache.get(req.qid)
    if vec is None:
        raise HTTPException(410, "query expired — run the search again")
    try:
        t0 = time.perf_counter()
        hits = knn_search(
            es,
            INDEX,
            vec,
            k=req.k + 1,
            num_candidates=500,
            filter_clauses=[{"term": {"clip_id": req.clip_id}}],
        )
        search_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        raise HTTPException(500, f"Clip expansion failed: {e}") from e
    out = [
        _chunk_payload(h) for h in hits if h["chunk_id"] != req.exclude_chunk
    ][: req.k]
    return {"hits": out, "search_ms": search_ms}


@app.get("/api/clip/{chunk_id}")
async def get_clip(chunk_id: str):
    res = es.get(index=INDEX, id=chunk_id, _source=["path"])
    path = Path(res["_source"]["path"]).resolve()
    # Serve only app-owned chunk files, even if the index is tampered with.
    if CHUNKS_DIR not in path.parents:
        raise HTTPException(403, "chunk path outside chunks directory")
    if not path.exists():
        raise HTTPException(404, "chunk file missing")
    return FileResponse(path, media_type="video/mp4")


def _reveal_in_file_manager(path: Path) -> None:
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["open", "-R", str(path)], check=False)
    elif system == "Windows":
        subprocess.run(["explorer", "/select,", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path.parent)], check=False)


@app.post("/api/reveal/{chunk_id}")
async def reveal(chunk_id: str):
    res = es.get(index=INDEX, id=chunk_id, _source=["clip_id"])
    clip_id = res["_source"]["clip_id"]
    manifest = _load_manifest()
    for entry in manifest.values():
        src = Path(entry["source"])
        if src.stem == clip_id and src.exists():
            _reveal_in_file_manager(src)
            return {"revealed": str(src)}
    raise HTTPException(404, "source clip not found in library folder")


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
