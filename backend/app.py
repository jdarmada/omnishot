"""
omnishot — folder-watch b-roll search.

Links one library folder on disk. Videos added there are indexed; files
removed from the folder leave the search corpus. Chunks stay in CHUNKS_DIR.

Usage:
    uvicorn backend.app:app --reload --port 8001

Env:
    WATCH_DIR   initial library folder   (default: ./clips)
    CHUNKS_DIR  where chunk files go     (default: ./chunks)
    BROLL_INDEX index name prefix        (default: broll → broll-flat, broll-hnsw,
                                          broll-bbq, broll-diskbbq)
    JINA_API_KEY, ES_URL, ES_API_KEY     as usual (.env)
"""
from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.chunk_video import CHUNKING_VERSION, chunk_video  # noqa: E402
from lib.embed_jina import EmbedConfig, JinaClient  # noqa: E402
from lib.embed_store import EmbedStore  # noqa: E402
from lib.index_elastic import (  # noqa: E402
    DEFAULT_VARIANT,
    VARIANTS,
    ChunkDoc,
    bulk_index,
    create_index,
    delete_ids,
    es_client,
    get_variant,
    index_name,
    index_stats,
    knn_search,
    last_bulk_error,
    list_ids,
)
from lib.ingest_logging import format_duration, window_description, window_summary  # noqa: E402
from lib.progress import DONE, EMBEDDING, FAILED, IngestProgress  # noqa: E402
from lib.sizing import (  # noqa: E402
    PROJECTION_SIZES,
    measured_ram_bytes,
    project_measured,
    theoretical,
)
from lib.video_proxy import make_video_input  # noqa: E402

load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s"
)
logger = logging.getLogger("omnishot")
logger.setLevel(os.environ.get("OMNISHOT_LOG_LEVEL", "INFO").upper())
# Per-request HEAD/GET lines from the Elasticsearch client are pure noise at INFO.
logging.getLogger("elastic_transport").setLevel(logging.WARNING)

CHUNKS_DIR = Path(os.environ.get("CHUNKS_DIR", "./chunks")).resolve()
INDEX = os.environ.get("BROLL_INDEX", "broll")
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
MANIFEST = CHUNKS_DIR / ".manifest.json"
LIBRARY_CFG = CHUNKS_DIR / ".library.json"
SCAN_EVERY = 4.0
DIMS = 1024
FRONTEND_DIST = ROOT / "frontend" / "dist"
DEFAULT_LIBRARY = Path(os.environ.get("WATCH_DIR", "./clips")).resolve()

@asynccontextmanager
async def lifespan(_: FastAPI):
    # OMNISHOT_DISABLE_WATCHER=1 lets tests import and exercise the API
    # without a live Elasticsearch or background ingest.
    _publish_manifest(_load_manifest())  # chunk files are servable before the watcher is up
    if os.environ.get("OMNISHOT_DISABLE_WATCHER") != "1":
        threading.Thread(target=watcher, daemon=True).start()
        for v in VARIANTS:
            threading.Thread(target=variant_worker, args=(v,), daemon=True).start()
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
    "library_total": 0,  # video files in the library folder
    "library_done": 0,  # ... fully embedded (no chunk pending)
}
events: list[dict] = []
progress = IngestProgress()  # chunk-level state of the clip being embedded

# Per-index indexing state, shown as one progress bar each in the UI.
variant_status: dict[str, dict] = {
    v.id: {
        "state": "starting",
        "current": None,
        "clips_done": 0,
        "clips_total": 0,
        "chunks_done": 0,
        "chunks_total": 0,
        "build_s": 0.0,  # cumulative time spent in bulk requests (persisted)
        "built_chunks": 0,  # chunks sent in those requests (persisted)
        "docs": None,
        "size_bytes": None,
    }
    for v in VARIANTS
}

# Read-only view of the manifest shared with the per-index workers. Entries are
# replaced (never mutated), so a shallow copy per save is a consistent snapshot.
_snapshot: dict = {}
_chunk_lookup: dict[str, tuple[str, str]] = {}  # chunk_id → (chunk path, source clip)
_manifest_ready = threading.Event()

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


def _publish_manifest(m: dict) -> None:
    global _snapshot, _chunk_lookup
    _chunk_lookup = {
        cid: (path, e["source"])
        for e in m.values()
        for cid, path in e["chunk_paths"].items()
    }
    _snapshot = dict(m)


def _save_manifest(m: dict) -> None:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m))
    _publish_manifest(m)


def _clip_key(p: Path) -> str:
    st = p.stat()
    return f"{p.name}:{st.st_size}:{st.st_mtime_ns}"


# ---------------------------------------------------------------------------
# Embed cache — chunk_id → vector. Lets a library re-index into a different
# Elasticsearch deployment (local ↔ cloud ↔ serverless) without re-paying
# the embedding API.
# ---------------------------------------------------------------------------

_embed_cache = EmbedStore(CHUNKS_DIR)  # chunk_id → vector, one file per chunk


def _watch_key(p: Path, watch_dir: Path) -> str:
    try:
        return str(p.resolve().relative_to(watch_dir))
    except ValueError:
        return p.name


def _clear_corpus(manifest: dict) -> None:
    """Remove every clip and its chunk files (used when switching libraries).

    The per-index workers notice the empty manifest and delete their documents.
    """
    for name in list(manifest.keys()):
        _remove_clip(name, manifest, quiet=True)
    _save_manifest({})


# A chunk that fails is put back at the end of the queue: up to this many tries
# per pass, with a growing pause before each retry. Whatever still fails is left
# pending while every embedded chunk gets indexed anyway.
CHUNK_ATTEMPTS = 3
CHUNK_RETRY_DELAY = 2.0
# Pause before a clip with pending chunks is picked up again (seconds, per failed pass).
CLIP_RETRY_BACKOFF = (10, 30, 120, 300)


def _ingest_clip(clip: Path, watch_dir: Path, manifest: dict) -> int:
    """Chunk and embed one clip (shared by every index), then record it.

    Chunks that cannot be embedded stay pending: the clip is recorded with the
    chunks that succeeded (flagged ``incomplete``) so they get indexed right away,
    and a later pass only embeds what is missing. Returns the pending chunk count.

    Indexing into each Elasticsearch index happens afterwards, independently,
    in the per-index workers.
    """
    status.update(state="processing", current=clip.name)
    progress.begin(clip.name)
    try:
        return _embed_clip(clip, watch_dir, manifest)
    finally:
        progress.finish()


def _embed_clip(clip: Path, watch_dir: Path, manifest: dict) -> int:
    """Body of ``_ingest_clip``, run while ``progress`` tracks the clip."""
    t_clip = time.perf_counter()
    chunks = chunk_video(clip, CHUNKS_DIR)
    shots: dict[int, list] = {}
    for c in chunks:
        shots.setdefault(getattr(c, "scene_index", 0), []).append(c)
    where = {  # chunk_id → (chunk x/c, scene s/S)
        c.chunk_id: (x, len(group), s, len(shots))
        for s, group in enumerate(shots.values(), start=1)
        for x, c in enumerate(group, start=1)
    }
    number = {c.chunk_id: n for n, c in enumerate(chunks, start=1)}
    total = len(chunks)
    video_len = format_duration(max((getattr(c, "scene_end_sec", None) or c.end_sec for c in chunks), default=0.0))
    prefix = f"{clip.name} [{video_len}]"

    todo = [c for c in chunks if c.chunk_id not in _embed_cache]
    progress.start(
        video_len,
        [[c.chunk_id for c in g] for g in shots.values()],
        {c.chunk_id for c in chunks} - {c.chunk_id for c in todo},
    )
    for c in chunks:
        if c.chunk_id in _embed_cache:
            logger.debug("%s [%d/%d] already embedded (cache)", clip.name, number[c.chunk_id], total)
    logger.info("%s 🎬 Starting embedding %d chunks (%d already cached)", prefix, len(todo), total - len(todo))

    attempts: dict[str, int] = {}
    queue = deque(todo)
    pending: list = []
    while queue:
        c = queue.popleft()
        tries = attempts.get(c.chunk_id, 0)
        if tries:
            time.sleep(CHUNK_RETRY_DELAY * tries)
        x, per_scene, s, scenes = where[c.chunk_id]
        where_txt = f"chunk {x}/{per_scene} of scene {s}/{scenes}"
        description = window_description(c)
        t0 = time.perf_counter()
        progress.mark(c.chunk_id, EMBEDDING)
        try:
            inp = make_video_input(c.path)
            logger.debug("%s · %s · proxy ready", clip.name, description)
            [vec] = jina.embed([inp], task="retrieval.passage", config=_cfg)
            logger.debug("%s · %s · embedding ready", clip.name, description)
            _embed_cache[c.chunk_id] = vec  # written to disk right away
            progress.mark(c.chunk_id, DONE)
            logger.info(
                "%s [%d/%d] Embedded %s in %s ✅",
                clip.name, number[c.chunk_id], total, where_txt, format_duration(time.perf_counter() - t0),
            )
        except Exception as e:
            progress.mark(c.chunk_id, FAILED)
            attempts[c.chunk_id] = tries + 1
            requeued = attempts[c.chunk_id] < CHUNK_ATTEMPTS
            logger.warning(
                "%s [%d/%d] ⚠️  %s failed after %s (attempt %d/%d), %s: %s",
                clip.name, number[c.chunk_id], total, where_txt, format_duration(time.perf_counter() - t0),
                attempts[c.chunk_id], CHUNK_ATTEMPTS, "requeued" if requeued else "left pending", e,
            )
            if requeued:
                queue.append(c)
            else:
                pending.append(c)

    done = [c for c in chunks if c.chunk_id in _embed_cache]
    if not done:
        logger.warning("%s: no chunk embedded; will retry", clip.name)
        return len(pending) or total
    key = _watch_key(clip, watch_dir)
    uploaded_at = time.strftime("%Y-%m-%d")
    entry = {
        "key": _clip_key(clip),
        "chunking_version": CHUNKING_VERSION,
        "source": str(clip),
        "chunk_ids": [c.chunk_id for c in done],
        "chunk_paths": {c.chunk_id: str(c.path) for c in done},
        "chunk_meta": {
            c.chunk_id: {
                "clip_id": c.clip_id,
                "start_sec": c.start_sec,
                "end_sec": c.end_sec,
                "duration": c.duration,
                "strategy": c.strategy,
                "uploaded_at": uploaded_at,
            }
            for c in done
        },
    }
    if pending:
        entry["incomplete"] = True
        entry["pending_paths"] = [str(c.path) for c in pending]
    manifest[key] = entry
    _save_manifest(manifest)
    for c in done:
        logger.debug("%s · %s · embedded", clip.name, window_description(c))
    log_event(f"{key} → {window_summary(done)} · embedded" + (f" · {len(pending)} chunks pending" if pending else ""))
    elapsed = format_duration(time.perf_counter() - t_clip)
    if pending:
        logger.warning(
            "%s 🏁 %d/%d chunks embedded in %s · %d pending, will retry",
            prefix, len(done), total, elapsed, len(pending),
        )
    else:
        logger.info("%s 🏁 %d chunks embedded in %s", prefix, total, elapsed)
    return len(pending)


def _remove_clip(name: str, manifest: dict, quiet: bool = False) -> None:
    """Drop a clip from the manifest, its chunk files and cached embeddings.

    Index documents are removed by the per-index workers.
    """
    entry = manifest.get(name)
    if not entry:
        return
    # The clip's folder holds its chunk files, scene cache and cached embeddings
    # (chunk ids repeat when the same filename is re-ingested, so none may survive).
    clip_dir = (CHUNKS_DIR / Path(entry["source"]).stem).resolve()
    if clip_dir.parent == CHUNKS_DIR.resolve():
        shutil.rmtree(clip_dir, ignore_errors=True)
    manifest.pop(name, None)
    _save_manifest(manifest)
    if not quiet:
        log_event(f"{name} removed from the library")
        logger.info("%s: removed from library", name)


def _refresh_library(on_disk: dict, manifest: dict) -> None:
    """Library-wide counters: videos on disk, and how many are fully embedded."""
    status["library_total"] = len(on_disk)
    status["library_done"] = sum(
        1 for name in on_disk if name in manifest and not manifest[name].get("incomplete")
    )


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


def _backfill_embed_cache(manifest: dict) -> None:
    """Copy embeddings already in Elasticsearch into the local cache.

    Lets a deployment switch (or an upgrade from the single-index layout) re-index
    without calling the embedding API. Sources: the legacy single index, then
    every variant index.
    """
    missing = {
        cid
        for e in manifest.values()
        for cid in e["chunk_ids"]
        if cid not in _embed_cache
    }
    if not missing:
        return
    added = 0
    for source in [INDEX, *(index_name(INDEX, v.id) for v in VARIANTS)]:
        todo = sorted(missing)
        for i in range(0, len(todo), 500):
            batch = todo[i : i + 500]
            try:
                res = es.mget(index=source, ids=batch, source_includes=["embedding"])
            except Exception:
                break  # source index absent on this deployment
            for doc in res["docs"]:
                if doc.get("found") and "embedding" in doc.get("_source", {}):
                    _embed_cache[doc["_id"]] = doc["_source"]["embedding"]
                    missing.discard(doc["_id"])
                    added += 1
        if not missing:
            break
    if added:
        logger.info("embed cache backfilled with %d vectors from Elasticsearch", added)


def _reconcile_manifest(manifest: dict) -> None:
    """Re-queue clips that can't be indexed from local data alone.

    Clips chunked with an older version are removed; clips lacking chunk
    metadata (single-index layout) or cached embeddings are simply dropped
    from the manifest so the watcher re-ingests them.
    """
    for name in list(manifest):
        if manifest[name].get("chunking_version") != CHUNKING_VERSION:
            _remove_clip(name, manifest, quiet=True)
    stale = [
        name
        for name, e in manifest.items()
        if not e.get("chunk_meta")
        or any(cid not in _embed_cache for cid in e["chunk_ids"])
    ]
    for name in stale:
        manifest.pop(name, None)
    if stale:
        _save_manifest(manifest)
        log_event(f"{len(stale)} clips queued for re-embedding")
        logger.info("reconcile: %d clips not ready locally, will re-ingest", len(stale))


def watcher() -> None:
    """Scan the library; chunk and embed new clips into the shared manifest."""
    global _watch_dir
    # Wait for Elasticsearch rather than dying if it isn't up yet.
    while True:
        try:
            es.info()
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
    retry_state: dict[str, tuple[int, float]] = {}  # clip → (failed passes, next try)
    watch_dir = _watch_dir

    while True:
        try:
            with _lib_lock:
                current_gen = _library_generation
                watch_dir = _watch_dir

            if current_gen != generation:
                generation = current_gen
                pending_sizes = {}
                retry_state = {}
                manifest = _load_manifest()
                try:
                    _backfill_embed_cache(manifest)
                    _reconcile_manifest(manifest)
                except Exception as e:
                    logger.warning("manifest reconcile failed: %s", e)
                _save_manifest(manifest)
                _manifest_ready.set()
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
            _refresh_library(on_disk, manifest)

            # Collect the full queue first so progress totals are known.
            to_ingest: list[tuple[str, Path]] = []
            now = time.monotonic()
            for name, p in on_disk.items():
                known = manifest.get(name)
                current = (
                    known and known["key"] == _clip_key(p)
                    and known.get("chunking_version") == CHUNKING_VERSION
                )
                if current and not known.get("incomplete"):
                    retry_state.pop(name, None)
                    continue
                if current:
                    # Some chunks are still pending: retry later, with a growing pause.
                    if now >= retry_state.get(name, (0, 0.0))[1]:
                        to_ingest.append((name, p))
                    continue
                size = p.stat().st_size
                if pending_sizes.get(name) != size:
                    pending_sizes[name] = size
                    continue
                del pending_sizes[name]
                to_ingest.append((name, p))

            for i, (name, p) in enumerate(to_ingest):
                known = manifest.get(name)
                resuming = bool(
                    known and known.get("incomplete") and known["key"] == _clip_key(p)
                    and known.get("chunking_version") == CHUNKING_VERSION
                )
                if known and not resuming:
                    _remove_clip(name, manifest)  # changed source: drop the old chunks
                status.update(queue_done=i, queue_total=len(to_ingest))
                pending = _ingest_clip(p, watch_dir, manifest)
                if pending:
                    fails = retry_state.get(name, (0, 0.0))[0]
                    delay = CLIP_RETRY_BACKOFF[min(fails, len(CLIP_RETRY_BACKOFF) - 1)]
                    retry_state[name] = (fails + 1, time.monotonic() + delay)
                    logger.info("%s: %d chunks pending, next attempt in %ds", name, pending, delay)
                else:
                    retry_state.pop(name, None)
                _refresh_status(manifest)
                _refresh_library(on_disk, manifest)

            _refresh_status(manifest)
            status.update(state="watching", current=None, queue_done=0, queue_total=0)
        except Exception as e:
            logger.error("watcher error: %s", e)
            status.update(state=f"error: {e}", current=None)
        time.sleep(SCAN_EVERY)


# ---------------------------------------------------------------------------
# Per-index workers — one thread per variant copies the shared manifest into
# its own Elasticsearch index, so each flavour has independent progress.
# ---------------------------------------------------------------------------


def _build_docs(name: str, entry: dict) -> list[ChunkDoc]:
    """Documents of one manifest entry, with embeddings from the local cache."""
    return [
        ChunkDoc(
            chunk_id=cid,
            path=entry["chunk_paths"][cid],
            uploader="library",
            tags=[],
            transcript=None,
            embedding=_embed_cache[cid],
            **entry["chunk_meta"][cid],
        )
        for cid in entry["chunk_ids"]
    ]


def _build_stats_file(variant_id: str) -> Path:
    return CHUNKS_DIR / f".index_stats.{variant_id}.json"


def _load_build_stats(variant_id: str) -> None:
    try:
        saved = json.loads(_build_stats_file(variant_id).read_text())
        variant_status[variant_id]["build_s"] = float(saved["build_s"])
        variant_status[variant_id]["built_chunks"] = int(saved["built_chunks"])
    except Exception:
        pass


def _save_build_stats(variant_id: str) -> None:
    st = variant_status[variant_id]
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    _build_stats_file(variant_id).write_text(
        json.dumps({"build_s": st["build_s"], "built_chunks": st["built_chunks"]})
    )


def _variant_progress(variant_id: str, snap: dict, indexed: dict) -> None:
    """Refresh the clips/chunks counters shown in the UI for one index."""
    st = variant_status[variant_id]
    st["clips_total"] = len(snap)
    st["chunks_total"] = sum(len(e["chunk_ids"]) for e in snap.values())
    st["clips_done"] = len(indexed)
    st["chunks_done"] = sum(len(ids) for ids in indexed.values())


def _sync_variant(variant, snap: dict, indexed: dict[str, tuple]) -> None:
    """One pass: delete stale documents, then index clips not yet present."""
    name = index_name(INDEX, variant.id)
    st = variant_status[variant.id]
    changed = False
    # Never let a bulk auto-create the index with a dynamic mapping (e.g. after the
    # cluster was recreated): re-create it with the right vector options first.
    create_index(es, name, dims=DIMS, index_options=variant.index_options)

    for clip in [c for c, ids in indexed.items() if c not in snap or snap[c]["chunk_ids"] != list(ids)]:
        keep = set(snap[clip]["chunk_ids"]) if clip in snap else set()
        delete_ids(es, name, [i for i in indexed[clip] if i not in keep])
        del indexed[clip]
        changed = True

    todo = [
        c for c, e in snap.items()
        if c not in indexed and all(cid in _embed_cache for cid in e["chunk_ids"])
    ]
    _variant_progress(variant.id, snap, indexed)
    for clip in todo:
        docs = _build_docs(clip, snap[clip])
        st.update(state="indexing", current=clip)
        t0 = time.perf_counter()
        ok = bulk_index(es, name, docs) == len(docs)
        if not ok:
            reason = last_bulk_error.get(name, "unknown error")
            raise RuntimeError(f"bulk indexing of {clip} failed: {reason}")
        # Only successful bulks feed the build-time rate used for projections.
        st["build_s"] += time.perf_counter() - t0
        st["built_chunks"] += len(docs)
        _save_build_stats(variant.id)
        indexed[clip] = tuple(d.chunk_id for d in docs)
        changed = True
        _variant_progress(variant.id, snap, indexed)
        # Stay responsive to library changes: stop the pass if the manifest moved.
        if _snapshot is not snap:
            break

    if changed:
        es.indices.refresh(index=name)
        st.update(index_stats(es, name))
    _variant_progress(variant.id, snap, indexed)
    st.update(state="ready", current=None)


def variant_worker(variant) -> None:
    """Keep ``<BROLL_INDEX>-<variant>`` in sync with the shared manifest."""
    name = index_name(INDEX, variant.id)
    st = variant_status[variant.id]
    _load_build_stats(variant.id)
    while True:
        try:
            create_index(es, name, dims=DIMS, index_options=variant.index_options)
            break
        except Exception as e:
            st.update(state="waiting for elasticsearch")
            logger.warning("%s: elasticsearch not ready (%s); retrying in 5s", name, e)
            time.sleep(5)
    _manifest_ready.wait()

    indexed: dict[str, tuple] = {}
    reconciled_gen = -1
    while True:
        try:
            snap = _snapshot
            if reconciled_gen != _library_generation:
                # Compare with what Elasticsearch actually holds: survives restarts
                # and deployment switches; orphan documents are removed.
                reconciled_gen = _library_generation
                snap = _snapshot
                present = list_ids(es, name)
                wanted = {cid for e in snap.values() for cid in e["chunk_ids"]}
                delete_ids(es, name, present - wanted)
                indexed = {
                    c: tuple(e["chunk_ids"])
                    for c, e in snap.items()
                    if set(e["chunk_ids"]) <= present
                }
                st.update(index_stats(es, name))
            _sync_variant(variant, snap, indexed)
        except Exception as e:
            logger.warning("%s: indexing error: %s", name, e)
            st.update(state=f"error: {e}")
            time.sleep(5)
        time.sleep(1.0)


class SearchRequest(BaseModel):
    query: str
    k: int = 9
    index: str = DEFAULT_VARIANT
    pick: Literal["best", "start"] = "best"


class ImageSearchRequest(BaseModel):
    image_b64: str
    k: int = 9
    index: str = DEFAULT_VARIANT
    pick: Literal["best", "start"] = "best"


class CompareRequest(BaseModel):
    query: Optional[str] = None  # noqa: UP045
    image_b64: Optional[str] = None  # noqa: UP045
    k: int = 10
    pick: Literal["best", "start"] = "best"


def _index_for(variant_id: str) -> str:
    """Elasticsearch index name for a variant id, or HTTP 400 if unknown."""
    try:
        get_variant(variant_id)
    except KeyError as e:
        known = ", ".join(v.id for v in VARIANTS)
        raise HTTPException(400, f"Unknown index '{variant_id}' (choose: {known})") from e
    return index_name(INDEX, variant_id)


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
        "indexes": [index_name(INDEX, v.id) for v in VARIANTS],
        "deployment": deployment,
    }


@app.get("/api/progress")
async def api_progress():
    """Chunk-level state of the clip being embedded (see ``lib/progress.py``)."""
    return {
        **progress.snapshot(),
        "library": {"total": status["library_total"], "done": status["library_done"]},
    }


@app.get("/api/status")
async def api_status():
    with _lib_lock:
        watch = str(_watch_dir)
    return {
        **status,
        "watch_dir": watch,
        "events": list(reversed(events)),
        "indexes": [
            {
                "id": v.id,
                "label": v.label,
                "description": v.description,
                "index": index_name(INDEX, v.id),
                **variant_status[v.id],
            }
            for v in VARIANTS
        ],
    }


@app.get("/api/recent")
async def recent(k: int = 9):
    """Most recently added clips (manifest preserves ingest order)."""
    manifest = _load_manifest()
    entries = [e for e in manifest.values() if e.get("chunk_ids") and e.get("chunk_meta")]
    hits = []
    for e in entries[-k:][::-1]:
        cid = e["chunk_ids"][0]
        meta = e["chunk_meta"][cid]
        hits.append(
            {
                "chunk_id": cid,
                "clip_id": meta["clip_id"],
                "score": 0.0,
                "duration": meta["duration"],
                "start_sec": meta["start_sec"],
                "end_sec": meta["end_sec"],
                "uploaded_at": meta.get("uploaded_at"),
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


Pick = Literal["best", "start"]


def _hits_payload(hits, exclude_id: str | None = None, k: int = 9, pick: str = "best"):
    """One card per clip, ranked by each clip's best score.

    ``pick`` chooses which scene represents the clip: its best-scoring one
    ("best") or the earliest matching one in the source ("start"). Other
    matching scenes are counted in ``more_matches``.
    """
    groups: dict[str, list[dict]] = {}
    for h in hits:
        if h["chunk_id"] == exclude_id:
            continue
        groups.setdefault(h["clip_id"], []).append(h)  # dicts keep best-first order
    out: list[dict] = []
    for group in groups.values():
        rep = min(group, key=lambda h: h["start_sec"]) if pick == "start" else group[0]
        out.append({**_chunk_payload(rep), "more_matches": len(group) - 1})
    return out[:k]


@app.post("/api/similar/{chunk_id}")
async def similar(chunk_id: str, index: str = DEFAULT_VARIANT, pick: Pick = "best"):
    idx = _index_for(index)
    try:
        vec = _embed_cache.get(chunk_id)
        if vec is None:
            doc = es.get(index=idx, id=chunk_id, source_includes=["embedding"])
            vec = doc["_source"]["embedding"]
        t0 = time.perf_counter()
        hits = knn_search(es, idx, vec, k=50, num_candidates=100)
        search_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        raise HTTPException(500, f"Similar search failed: {e}") from e
    return {
        "hits": _hits_payload(hits, exclude_id=chunk_id, pick=pick),
        "embed_ms": 0.0,
        "search_ms": search_ms,
        "qid": _remember_qvec(vec),
    }


@app.post("/api/search_image")
async def search_image(req: ImageSearchRequest):
    idx = _index_for(req.index)
    try:
        t0 = time.perf_counter()
        [qv] = jina.embed(
            [{"image": req.image_b64}], task="retrieval.query", config=_cfg
        )
        embed_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        hits = knn_search(es, idx, qv, k=50, num_candidates=100)
        search_ms = (time.perf_counter() - t1) * 1000
    except Exception as e:
        raise HTTPException(500, f"Image search failed: {e}") from e
    return {
        "hits": _hits_payload(hits, k=req.k, pick=req.pick),
        "embed_ms": embed_ms,
        "search_ms": search_ms,
        "qid": _remember_qvec(qv),
    }


@app.post("/api/search")
async def search(req: SearchRequest):
    idx = _index_for(req.index)
    try:
        t0 = time.perf_counter()
        [qv] = jina.embed([req.query], task="retrieval.query", config=_cfg)
        embed_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        hits = knn_search(es, idx, qv, k=50, num_candidates=100)
        search_ms = (time.perf_counter() - t1) * 1000
    except Exception as e:
        raise HTTPException(500, f"Search failed: {e}") from e
    return {
        "hits": _hits_payload(hits, k=req.k, pick=req.pick),
        "embed_ms": embed_ms,
        "search_ms": search_ms,
        "qid": _remember_qvec(qv),
    }


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


COMPARE_RUNS = 3  # timed runs per index (after one warm-up), median reported


@app.post("/api/compare")
async def compare(req: CompareRequest):
    """Run one query on every index: latency, recall against the exact scan, top hits.

    The query is embedded once. ``flat`` (brute force) is the exact baseline, so
    ``recall`` is the share of its top-k chunks an index also returns.
    """
    if bool(req.query) == bool(req.image_b64):
        raise HTTPException(400, "Give either 'query' or 'image_b64'")
    try:
        t0 = time.perf_counter()
        payload = req.query if req.query else {"image": req.image_b64}
        [qv] = jina.embed([payload], task="retrieval.query", config=_cfg)
        embed_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        raise HTTPException(500, f"Compare failed: {e}") from e
    results: dict[str, tuple[list, float] | str] = {}
    for v in VARIANTS:
        idx = index_name(INDEX, v.id)
        try:
            knn_search(es, idx, qv, k=50, num_candidates=100)  # warm-up
            timings, hits = [], []
            for _ in range(COMPARE_RUNS):
                t1 = time.perf_counter()
                hits = knn_search(es, idx, qv, k=50, num_candidates=100)
                timings.append((time.perf_counter() - t1) * 1000)
            results[v.id] = (hits, _median(timings))
        except Exception as e:  # one broken index (e.g. missing license) must not hide the others
            results[v.id] = str(e)
    exact = results.get("flat")
    if isinstance(exact, str):
        raise HTTPException(500, f"Compare failed: brute-force baseline unavailable: {exact}")
    baseline = {h["chunk_id"] for h in exact[0][: req.k]}
    out = []
    for v in VARIANTS:
        res = results[v.id]
        if isinstance(res, str):
            out.append({"id": v.id, "label": v.label, "error": res, "search_ms": None,
                        "recall": None, "chunk_ids": [], "hits": []})
            continue
        hits, ms = res
        if not hits and baseline:
            out.append({"id": v.id, "label": v.label, "search_ms": None, "recall": None,
                        "chunk_ids": [], "hits": [],
                        "error": "index returned nothing (still empty? check its card)"})
            continue
        top = [h["chunk_id"] for h in hits[: req.k]]
        out.append(
            {
                "id": v.id,
                "label": v.label,
                "search_ms": ms,
                "recall": len(baseline & set(top)) / len(baseline) if baseline else None,
                "chunk_ids": top,
                "hits": _hits_payload(hits, k=req.k, pick=req.pick),
            }
        )
    return {
        "embed_ms": embed_ms,
        "k": req.k,
        "runs": COMPARE_RUNS,
        "indexes": out,
        "qid": _remember_qvec(qv),
    }


def _jvm_heap() -> dict | None:
    try:
        node = next(iter(es.nodes.stats(metric="jvm")["nodes"].values()))
        mem = node["jvm"]["mem"]
        return {"used_bytes": mem["heap_used_in_bytes"], "max_bytes": mem["heap_max_in_bytes"]}
    except Exception:
        return None  # e.g. Serverless doesn't expose node stats


@app.get("/api/stats")
async def stats():
    """Size, build time and off-heap RAM per index, plus 1M/10M/100M projections."""
    indexes = []
    for v in VARIANTS:
        st = variant_status[v.id]
        live = index_stats(es, index_name(INDEX, v.id))
        itype = v.index_options["type"]
        ram = measured_ram_bytes(itype, live["off_heap"])
        # Tiny segments are searched without a graph, so .vex is empty on small
        # corpora: add the estimated HNSW graph (m=16) rather than under-report.
        graph_estimated = bool(
            itype in ("hnsw", "bbq_hnsw") and ram is not None and live["docs"]
            and not live["off_heap"].get("total_vex_size_bytes", 0)
        )
        if graph_estimated:
            ram += live["docs"] * 4 * 16
        indexes.append(
            {
                "id": v.id,
                "label": v.label,
                "type": itype,
                "docs": live["docs"],
                "size_bytes": live["size_bytes"],
                "off_heap": live["off_heap"],
                "ram_bytes": ram,
                "graph_estimated": graph_estimated,
                "build_s": st["build_s"],
                "built_chunks": st["built_chunks"],
                "measured": project_measured(
                    PROJECTION_SIZES, live["docs"], live["size_bytes"], ram,
                    st["build_s"], st["built_chunks"],
                ),
                "theory": {n: theoretical(itype, n, DIMS) for n in PROJECTION_SIZES},
            }
        )
    return {"dims": DIMS, "sizes": list(PROJECTION_SIZES), "heap": _jvm_heap(), "indexes": indexes}


class ClipMatchesRequest(BaseModel):
    qid: str
    clip_id: str
    # typing.Optional (not `str | None`): Pydantic evaluates annotations at
    # runtime and PEP 604 unions don't eval on Python 3.9.
    exclude_chunk: Optional[str] = None  # noqa: UP045
    k: int = 12
    index: str = DEFAULT_VARIANT


@app.post("/api/clip_matches")
async def clip_matches(req: ClipMatchesRequest):
    """All scenes of one clip that match the original query, ranked.

    Uses the cached query vector, so expanding costs a filtered kNN only —
    no embedding API call.
    """
    idx = _index_for(req.index)
    vec = _qvec_cache.get(req.qid)
    if vec is None:
        raise HTTPException(410, "query expired — run the search again")
    try:
        t0 = time.perf_counter()
        hits = knn_search(
            es,
            idx,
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


def _locate_chunk(chunk_id: str) -> tuple[str, str]:
    """(chunk file, source clip) of a chunk, from the shared manifest."""
    found = _chunk_lookup.get(chunk_id)
    if found is None:
        raise HTTPException(404, "unknown chunk")
    return found


@app.get("/api/clip/{chunk_id}")
async def get_clip(chunk_id: str):
    path = Path(_locate_chunk(chunk_id)[0]).resolve()
    # Serve only app-owned chunk files, even if the manifest is tampered with.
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
    src = Path(_locate_chunk(chunk_id)[1])
    if not src.exists():
        raise HTTPException(404, "source clip not found in library folder")
    _reveal_in_file_manager(src)
    return {"revealed": str(src)}


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
