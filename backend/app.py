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
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.chunk_video import CHUNKING_VERSION, plan_video  # noqa: E402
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
from lib.pipeline import ClipRun, IngestPipeline  # noqa: E402
from lib.progress import DONE, EMBEDDING, FAILED, IngestProgress  # noqa: E402
from lib.sizing import (  # noqa: E402
    PROJECTION_SIZES,
    measured_ram_bytes,
    project_measured,
    theoretical,
)
from lib.threadboard import ThreadBoard  # noqa: E402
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
        pipeline.start()
        threading.Thread(target=indexer, name="indexer", daemon=True).start()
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
progress = IngestProgress()  # chunk-level state of the clips being embedded
board = ThreadBoard()  # what each pipeline thread is doing, for the monitor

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


_TEXT_VEC_MAX = 256
_text_vec_cache: OrderedDict[str, list[float]] = OrderedDict()  # query text → its vector (search as you type)
_text_vec_lock = threading.Lock()


def _embed_query_text(text: str) -> tuple[list[float], bool]:
    """Vector of a text query, and whether it came from the cache (no Jina call).

    Typing, correcting and retyping repeats the same texts; the model and its settings are fixed
    for the process, so the text alone identifies the vector.
    """
    with _text_vec_lock:
        if text in _text_vec_cache:
            _text_vec_cache.move_to_end(text)
            return _text_vec_cache[text], True
    [vec] = jina.embed([text], task="retrieval.query", config=_cfg)
    with _text_vec_lock:
        _text_vec_cache[text] = vec
        while len(_text_vec_cache) > _TEXT_VEC_MAX:
            _text_vec_cache.popitem(last=False)
    return vec, False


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
    with _manifest_lock:  # one writer at a time: scanner, pipeline and library switches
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


# A chunk that fails goes back to the end of the embedding queue: up to this many tries per
# pass, with a growing pause before each retry. Whatever still fails stays pending while
# every embedded chunk gets indexed anyway.
CHUNK_ATTEMPTS = 3
CHUNK_RETRY_DELAY = 2.0
# Pause before a clip with pending chunks is picked up again (seconds, per failed pass).
CLIP_RETRY_BACKOFF = (10, 30, 120, 300)
# A search looks at the SEARCH_DEPTH nearest chunks, then shows up to MAX_CARDS clips among them
# (the page reveals them nine at a time): a few long clips can no longer fill the whole list.
SEARCH_DEPTH = 200
SEARCH_CANDIDATES = 400
MAX_CARDS = 30
BULK_SIZE = int(os.environ.get("BULK_SIZE", "100"))  # documents per Elasticsearch bulk request
EMBED_WORKERS = int(os.environ.get("EMBED_WORKERS", "3"))  # most parallel Jina requests (lowered on 429)
CHUNK_WORKERS = int(os.environ.get("CHUNK_WORKERS", "0")) or None  # chunker threads; default from the CPU count
CHUNK_QUEUE = int(os.environ.get("CHUNK_QUEUE", "200"))  # chunks cut and waiting for an embedding worker
# The indexer buffers embedded chunks and sends them when BULK_SIZE are waiting, when nothing new
# arrived for FLUSH_IDLE seconds, or when the oldest has waited FLUSH_MAX_AGE seconds.
FLUSH_IDLE = float(os.environ.get("FLUSH_IDLE", "5"))
FLUSH_MAX_AGE = float(os.environ.get("FLUSH_MAX_AGE", "30"))

# The manifest is shared by the scanner, the pipeline and the indexer: every access goes
# through this lock, and it is only ever mutated in place (never rebound).
_manifest: dict = {}
_manifest_lock = threading.RLock()
_retry_state: dict[str, tuple[int, float]] = {}  # clip → (failed passes, next try); under the lock
_index_wakeup = threading.Event()  # set whenever the manifest changed


def _chunk_clip(name: str, clip: Path, extra: dict) -> ClipRun:
    """Pipeline stage 1: split a clip into scenes and chunks (one clip at a time)."""
    status.update(state="processing", current=name)
    progress.begin(name)
    t_clip = time.perf_counter()
    key = _clip_key(clip)  # of the file as chunked: a later edit must not inherit these chunks

    def on_progress(stage: str, done: int, total: int) -> None:
        board.busy(f"{clip.name} · {stage}" + (f" {done}/{total}" if total else ""))

    plan = plan_video(clip, CHUNKS_DIR, on_progress=on_progress)
    chunks = plan.chunks
    shots: dict[int, list] = {}
    for c in chunks:
        shots.setdefault(getattr(c, "scene_index", 0), []).append(c)
    where = {  # chunk_id → (chunk x/c, scene s/S)
        c.chunk_id: (x, len(group), s, len(shots))
        for s, group in enumerate(shots.values(), start=1)
        for x, c in enumerate(group, start=1)
    }
    video_len = format_duration(max((getattr(c, "scene_end_sec", None) or c.end_sec for c in chunks), default=0.0))
    todo = [c for c in chunks if c.chunk_id not in _embed_cache]
    progress.start(
        name,
        video_len,
        [[c.chunk_id for c in g] for g in shots.values()],
        {c.chunk_id for c in chunks} - {c.chunk_id for c in todo},
    )
    number = {c.chunk_id: n for n, c in enumerate(chunks, start=1)}
    for c in chunks:
        if c.chunk_id in _embed_cache:
            logger.debug("%s [%d/%d] already embedded (cache)", clip.name, number[c.chunk_id], len(chunks))
    prefix = f"{clip.name} [{video_len}]"
    logger.info("%s 🎬 Starting embedding %d chunks (%d already cached)", prefix, len(todo), len(chunks) - len(todo))
    return ClipRun(
        name=name, clip=clip, chunks=chunks, todo=todo,
        data={
            "where": where, "number": number, "prefix": prefix, "key": key, "t_clip": t_clip,
            "plan": plan, **extra,
        },
    )


def _extract_chunk(run: ClipRun, c) -> None:
    """Pipeline stage 1b: write one chunk file; the chunk is queued for embedding right after."""
    board.busy(f"{run.clip.name} · cutting chunk {run.data['number'][c.chunk_id]}/{len(run.chunks)}")
    run.data["plan"].extract(c)


_staged: list[tuple[ClipRun, Any]] = []  # embedded chunks the manifest does not know yet
_stage_lock = threading.Lock()  # taken after _manifest_lock, never before
_stage_changed = 0.0  # monotonic time of the last chunk staged or clip recorded


def _chunk_record(c, uploaded_at: str) -> dict:
    return {
        "clip_id": c.clip_id,
        "start_sec": c.start_sec,
        "end_sec": c.end_sec,
        "duration": c.duration,
        "strategy": c.strategy,
        "uploaded_at": uploaded_at,
    }


def _stage_chunk(run: ClipRun, c) -> None:
    """An embedded chunk waits here for the indexer's next flush, which commits it to the manifest."""
    global _stage_changed
    with _stage_lock:
        _staged.append((run, c))
        _stage_changed = time.monotonic()
        waiting = len(_staged)
    if waiting == 1 or waiting % BULK_SIZE == 0:  # buffer started, or a bulk is full: the indexer checks its clock
        _index_wakeup.set()


def _unstage(name: str) -> None:
    """The clip is recorded as a whole (or gone): its staged chunks are no longer needed."""
    global _stage_changed
    with _stage_lock:
        _staged[:] = [(r, c) for r, c in _staged if r.name != name]
        _stage_changed = time.monotonic()


def _commit_staged() -> int:
    """Record the staged chunks in the manifest (one write), so the indexer may send them.

    A clip still being embedded gets a partial entry flagged ``incomplete``: should the backend
    stop here, the next start resumes it from the cached vectors. Returns the chunks committed.
    """
    with _manifest_lock:
        with _stage_lock:
            items = list(_staged)
            _staged.clear()
        uploaded_at = time.strftime("%Y-%m-%d")
        work: dict[str, dict] = {}
        added = 0
        for run, c in items:
            if run.generation != _library_generation:
                continue
            entry = work.get(run.name)
            if entry is None:
                base = _manifest.get(run.name)
                entry = {**base} if base else {
                    "key": run.data["key"], "chunking_version": CHUNKING_VERSION, "source": str(run.clip),
                    "chunk_ids": [], "chunk_paths": {}, "chunk_meta": {}, "incomplete": True,
                }
                entry["chunk_ids"] = list(entry["chunk_ids"])
                entry["chunk_paths"] = dict(entry["chunk_paths"])
                entry["chunk_meta"] = dict(entry["chunk_meta"])
                work[run.name] = entry
            if entry["key"] != run.data["key"] or c.chunk_id in entry["chunk_paths"]:
                continue  # another version of the source owns this entry, or the chunk is recorded
            entry["chunk_ids"].append(c.chunk_id)
            entry["chunk_paths"][c.chunk_id] = str(c.path)
            entry["chunk_meta"][c.chunk_id] = _chunk_record(c, uploaded_at)
            added += 1
        if added:
            _manifest.update(work)
            _save_manifest(_manifest)
            _refresh_status(_manifest)
        return added


def _embed_chunk(run: ClipRun, c) -> None:
    """Pipeline stage 2 (pool): proxy + Jina for one chunk; the vector is stored on success."""
    x, per_scene, s, scenes = run.data["where"][c.chunk_id]
    t0 = time.perf_counter()
    progress.mark(run.name, c.chunk_id, EMBEDDING)
    description = window_description(c)
    inp = make_video_input(c.path)
    logger.debug("%s · %s · proxy ready", run.clip.name, description)
    [vec] = jina.embed([inp], task="retrieval.passage", config=_cfg)
    logger.debug("%s · %s · embedding ready", run.clip.name, description)
    _embed_cache[c.chunk_id] = vec  # written to disk right away
    _stage_chunk(run, c)
    progress.mark(run.name, c.chunk_id, DONE)
    logger.info(
        "%s [%d/%d] Embedded chunk %d/%d of scene %d/%d in %s ✅",
        run.clip.name, run.data["number"][c.chunk_id], len(run.chunks), x, per_scene, s, scenes,
        format_duration(time.perf_counter() - t0),
    )


def _chunk_failed(run: ClipRun, c, error: Exception, attempt: int, requeued: bool, elapsed: float) -> None:
    x, per_scene, s, scenes = run.data["where"][c.chunk_id]
    progress.mark(run.name, c.chunk_id, FAILED)
    logger.warning(
        "%s [%d/%d] ⚠️  chunk %d/%d of scene %d/%d failed after %s (attempt %d/%d), %s: %s",
        run.clip.name, run.data["number"][c.chunk_id], len(run.chunks), x, per_scene, s, scenes,
        format_duration(elapsed), attempt, CHUNK_ATTEMPTS, "requeued" if requeued else "left pending", error,
    )


def _schedule_retry(name: str, pending: int) -> None:
    """Back off before a clip with ``pending`` chunks is picked up again (call under the lock)."""
    if pending:
        fails = _retry_state.get(name, (0, 0.0))[0]
        delay = CLIP_RETRY_BACKOFF[min(fails, len(CLIP_RETRY_BACKOFF) - 1)]
        _retry_state[name] = (fails + 1, time.monotonic() + delay)
        logger.info("%s: %d chunks pending, next attempt in %ds", name, pending, delay)
    else:
        _retry_state.pop(name, None)


def _finish_clip(run: ClipRun) -> int:
    """Pipeline stage 3: record the clip in the manifest and hand it to the indexer.

    Chunks that could not be embedded stay pending: the clip is recorded with the ones
    that succeeded (flagged ``incomplete``) so they get indexed right away, and a later
    pass only embeds what is missing. Returns the pending chunk count.
    """
    clip, name, chunks, pending = run.clip, run.name, run.chunks, list(run.pending)
    total, prefix = len(chunks), run.data["prefix"]
    try:
        left = {c.chunk_id for c in pending}
        done = [c for c in chunks if c.chunk_id in _embed_cache and c.chunk_id not in left]
        if not done:
            logger.warning("%s: no chunk embedded; will retry", clip.name)
            with _manifest_lock:
                _schedule_retry(name, len(pending) or total)
            return len(pending) or total
        uploaded_at = time.strftime("%Y-%m-%d")
        entry = {
            "key": run.data["key"],
            "chunking_version": CHUNKING_VERSION,
            "source": str(clip),
            "chunk_ids": [c.chunk_id for c in done],
            "chunk_paths": {c.chunk_id: str(c.path) for c in done},
            "chunk_meta": {c.chunk_id: _chunk_record(c, uploaded_at) for c in done},
        }
        if pending:
            entry["incomplete"] = True
            entry["pending_paths"] = [str(c.path) for c in pending]
        manifest = run.data.get("manifest", _manifest)
        with _manifest_lock:
            if run.generation != _library_generation:  # library switched while this was recorded
                return len(pending)
            manifest[name] = entry
            _save_manifest(manifest)
            _schedule_retry(name, len(pending))
            _refresh_status(manifest)
        _index_wakeup.set()
        for c in done:
            logger.debug("%s · %s · embedded", clip.name, window_description(c))
        note = f" · {len(pending)} chunks pending" if pending else ""
        log_event(f"{name} → {window_summary(done)} · embedded{note}")
        elapsed = format_duration(time.perf_counter() - run.data["t_clip"])
        if pending:
            logger.warning(
                "%s 🏁 %d/%d chunks embedded in %s · %d pending, will retry",
                prefix, len(done), total, elapsed, len(pending),
            )
        else:
            logger.info("%s 🏁 %d chunks embedded in %s", prefix, total, elapsed)
        return len(pending)
    finally:
        _clip_finished(name)


def _clip_finished(name: str) -> None:
    """A clip left the pipeline (recorded, dropped or failed): update the live state."""
    _unstage(name)
    progress.finish(name)
    status["queue_done"] += 1
    nxt = progress.snapshot()
    status.update(state="processing" if nxt["clip"] else "watching", current=nxt["clip"])


def _clip_aborted(name: str, error: Exception | None) -> None:
    """The pipeline gave up on a clip before recording it (``error`` is None if it was dropped)."""
    if error is not None:
        with _manifest_lock:
            _schedule_retry(name, 1)
    _clip_finished(name)


def _describe_chunk(run: ClipRun, c) -> str:
    x, per_scene, s, scenes = run.data["where"][c.chunk_id]
    return f"{run.clip.name} · scene {s}/{scenes} · chunk {x}/{per_scene}"


pipeline = IngestPipeline(
    chunk_fn=_chunk_clip,
    extract_fn=_extract_chunk,
    embed_fn=_embed_chunk,
    finish_fn=_finish_clip,
    generation_fn=lambda: _library_generation,
    on_failure=_chunk_failed,
    on_abort=_clip_aborted,
    board=board,
    describe=_describe_chunk,
    workers=EMBED_WORKERS,
    chunk_workers=CHUNK_WORKERS,
    max_ready=CHUNK_QUEUE,
    attempts=CHUNK_ATTEMPTS,
    retry_delay=CHUNK_RETRY_DELAY,
)


board.register("chunker", "CHUNKER", [f"chunker-{i + 1}" for i in range(pipeline.chunk_workers)], "clips")
board.register("embed", "EMBED", [f"embed-{i + 1}" for i in range(pipeline.workers)], "chunks")
board.register("indexer", "INDEXER", ["indexer"], "docs")
board.set_queue("chunker", lambda: pipeline.queue_sizes()["clips"])
board.set_queue("embed", lambda: pipeline.queue_sizes()["chunks"])
board.set_queue("indexer", lambda: _index_backlog())


def _ingest_clip(clip: Path, watch_dir: Path, manifest: dict) -> int:
    """Chunk, embed and record one clip in the calling thread; returns its pending chunks.

    The running backend uses the threaded ``pipeline`` instead; this runs the same stages
    inline (no workers), which is what the tests and one-off scripts want.
    """
    return pipeline.run_sync(_watch_key(clip, watch_dir), clip, {"manifest": manifest, "watch_dir": watch_dir})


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

    # The manifest lock makes the switch atomic for the pipeline: no clip of the old library
    # can be recorded between clearing the corpus and bumping the generation.
    with _lib_lock, _manifest_lock:
        if path == _watch_dir:
            return _watch_dir
        old = _watch_dir
        if clear:
            _clear_corpus(_load_manifest())
            _manifest.clear()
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
    """Scan the library and hand new or changed clips to the ingestion pipeline."""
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
                with _manifest_lock:
                    _retry_state.clear()
                    _manifest.clear()
                    _manifest.update(_load_manifest())
                    try:
                        _backfill_embed_cache(_manifest)
                        _reconcile_manifest(_manifest)
                    except Exception as e:
                        logger.warning("manifest reconcile failed: %s", e)
                    _save_manifest(_manifest)
                    _refresh_status(_manifest)
                _manifest_ready.set()
                _index_wakeup.set()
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
            busy = pipeline.in_flight()

            to_submit: list[tuple[str, Path]] = []
            with _manifest_lock:
                for name in [n for n in _manifest if n not in on_disk and n not in busy]:
                    _remove_clip(name, _manifest)
                for name in [n for n in _retry_state if n not in on_disk]:
                    del _retry_state[name]
                _refresh_library(on_disk, _manifest)
                now = time.monotonic()
                for name, p in on_disk.items():
                    if name in busy:
                        continue
                    known = _manifest.get(name)
                    current = bool(
                        known and known["key"] == _clip_key(p)
                        and known.get("chunking_version") == CHUNKING_VERSION
                    )
                    if current and not known.get("incomplete"):
                        _retry_state.pop(name, None)
                        continue
                    if known and not current:
                        _retry_state.pop(name, None)  # the source changed: no backoff
                    elif now < _retry_state.get(name, (0, 0.0))[1]:
                        continue  # backing off after a failed or incomplete pass
                    if not current:
                        size = p.stat().st_size
                        if pending_sizes.get(name) != size:
                            pending_sizes[name] = size  # wait until the file stops growing
                            continue
                        del pending_sizes[name]
                        if known:
                            _remove_clip(name, _manifest)  # changed source: drop the old chunks
                    to_submit.append((name, p))

            if to_submit:
                if not busy:  # a new batch: restart the counters shown in the UI
                    status.update(queue_done=0, queue_total=0)
                status["queue_total"] += len(to_submit)
            for name, p in to_submit:
                pipeline.submit(name, p, generation=generation)
            with _manifest_lock:
                _refresh_status(_manifest)
            if not pipeline.in_flight():
                status.update(state="watching", current=None, queue_done=0, queue_total=0)
        except Exception as e:
            logger.error("watcher error: %s", e)
            status.update(state=f"error: {e}", current=None)
        time.sleep(SCAN_EVERY)


# ---------------------------------------------------------------------------
# Indexer — one thread copies the shared manifest into the four Elasticsearch
# indexes, each flavour keeping its own progress and build time.
# ---------------------------------------------------------------------------


def _doc_for(entry: dict, chunk_id: str) -> ChunkDoc:
    """Document of one chunk of a manifest entry, with its embedding from the local cache."""
    return ChunkDoc(
        chunk_id=chunk_id,
        path=entry["chunk_paths"][chunk_id],
        uploader="library",
        tags=[],
        transcript=None,
        embedding=_embed_cache[chunk_id],
        **entry["chunk_meta"][chunk_id],
    )


def _missing(snap: dict, indexed: dict[str, tuple]) -> list[tuple[str, str]]:
    """``(clip, chunk id)`` of the embedded chunks the manifest holds and this index lacks."""
    out = []
    for clip, entry in snap.items():
        have = set(indexed.get(clip, ()))
        out.extend((clip, cid) for cid in entry["chunk_ids"] if cid not in have and cid in _embed_cache)
    return out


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
    st["clips_done"] = sum(1 for c, ids in indexed.items() if c in snap and set(snap[c]["chunk_ids"]) <= set(ids))
    st["chunks_done"] = sum(len(ids) for ids in indexed.values())


def _prune_variant(variant, snap: dict, indexed: dict[str, tuple]) -> bool:
    """Create the index if needed and delete the documents of removed or changed clips."""
    name = index_name(INDEX, variant.id)
    changed = False
    # Never let a bulk auto-create the index with a dynamic mapping (e.g. after the
    # cluster was recreated): re-create it with the right vector options first.
    create_index(es, name, dims=DIMS, index_options=variant.index_options)
    for clip in list(indexed):
        keep = set(snap[clip]["chunk_ids"]) if clip in snap else set()
        stale = [i for i in indexed[clip] if i not in keep]
        if not stale:
            continue
        delete_ids(es, name, stale)
        kept = tuple(i for i in indexed[clip] if i in keep)
        if kept:
            indexed[clip] = kept
        else:
            del indexed[clip]
        changed = True
    _variant_progress(variant.id, snap, indexed)
    return changed


def _index_pending(variant, snap: dict, indexed: dict[str, tuple]) -> bool:
    """Bulk-index what the manifest holds and this index lacks, in full bulks across clips.

    Returns whether anything was sent.
    """
    todo = _missing(snap, indexed)
    if not todo:
        return False
    name = index_name(INDEX, variant.id)
    st = variant_status[variant.id]
    st.update(state="indexing", current=todo[0][0])
    for i in range(0, len(todo), BULK_SIZE):
        batch = todo[i : i + BULK_SIZE]
        docs = [_doc_for(snap[clip], cid) for clip, cid in batch]
        # Busy only while the bulk request is out: waiting for work is not indexing time.
        board.busy(f"{len(docs)} chunks → {variant.id} ({i + len(batch)}/{len(todo)})")
        t0 = time.perf_counter()
        try:
            sent = bulk_index(es, name, docs, chunk_size=BULK_SIZE)
        finally:
            board.idle()
        if sent != len(docs):
            reason = last_bulk_error.get(name, "unknown error")
            raise RuntimeError(f"bulk indexing into {name} failed: {reason}")
        # Only successful bulks feed the build-time rate used for projections.
        st["build_s"] += time.perf_counter() - t0
        st["built_chunks"] += len(docs)
        board.tick(len(docs))
        _save_build_stats(variant.id)
        for clip, cid in batch:
            indexed[clip] = (*indexed.get(clip, ()), cid)
        st["current"] = batch[-1][0]
        _variant_progress(variant.id, snap, indexed)
        if _snapshot is not snap:  # stay responsive to library changes
            break
    return True


def _finish_variant(variant, snap: dict, indexed: dict[str, tuple], changed: bool) -> None:
    name = index_name(INDEX, variant.id)
    st = variant_status[variant.id]
    if changed:
        es.indices.refresh(index=name)
        st.update(index_stats(es, name))
    _variant_progress(variant.id, snap, indexed)
    st.update(state="ready", current=None)


_index_states: dict[str, dict[str, tuple]] = {}  # per index: clip → chunk ids it holds (indexer thread)


def _index_backlog() -> int:
    """Documents waiting for Elasticsearch: staged ones plus what the least advanced index lacks."""
    snap, states = _snapshot, _index_states
    behind = max((len(_missing(snap, states.get(v.id, {}))) for v in VARIANTS), default=0)
    with _stage_lock:
        return behind + len(_staged)


def _flush_due(buffered: int, changed: float, first_seen: float | None, now: float) -> bool:
    """Whether the embedded chunks waiting for Elasticsearch should be sent now.

    ``changed`` is when something last joined the buffer, ``first_seen`` when it stopped being empty.
    """
    if not buffered:
        return False
    if buffered >= BULK_SIZE or now - changed >= FLUSH_IDLE:
        return True
    return first_seen is not None and now - first_seen >= FLUSH_MAX_AGE


def _sync_variant(variant, snap: dict, indexed: dict[str, tuple]) -> None:
    """One pass over a single index: delete stale documents, then index what is missing."""
    changed = _prune_variant(variant, snap, indexed)
    changed = _index_pending(variant, snap, indexed) or changed
    _finish_variant(variant, snap, indexed, changed)


def _sync_all(states: dict[str, dict[str, tuple]], snap: dict, index: bool = True) -> None:
    """One pass over the four indexes: delete stale documents and, when ``index``, send what is missing."""
    changed = dict.fromkeys(states, False)
    failed: set[str] = set()

    def attempt(variant, action) -> None:
        if variant.id in failed:
            return
        try:
            action()
        except Exception as e:
            failed.add(variant.id)
            name = index_name(INDEX, variant.id)
            logger.warning("%s: indexing error: %s", name, e)
            variant_status[variant.id].update(state=f"error: {e}")

    for v in VARIANTS:
        attempt(v, lambda v=v: changed.__setitem__(v.id, _prune_variant(v, snap, states[v.id])))
    last = None
    if index:
        def waiting() -> set[str]:
            return {c for v in VARIANTS for c, _ in _missing(snap, states[v.id])}

        before = waiting()  # clips that some index still lacks
        for v in VARIANTS:
            attempt(v, lambda v=v: changed.__setitem__(
                v.id, _index_pending(v, snap, states[v.id]) or changed[v.id]
            ))
        if before:
            last = f"{len(before)} clips  " + " ".join(
                f"{v.id} {'✗' if v.id in failed else '✓'}" for v in VARIANTS
            )
    for v in VARIANTS:
        attempt(v, lambda v=v: _finish_variant(v, snap, states[v.id], changed[v.id]))
    if failed:
        board.error(f"{len(failed)} index(es) failing: {', '.join(sorted(failed))}")
        time.sleep(5)
    board.idle(last)


def indexer() -> None:
    """Keep every ``<BROLL_INDEX>-<variant>`` index in sync with the shared manifest.

    One thread serves the four indexes in turn: Jina, not Elasticsearch, is the bottleneck,
    and indexing one flavour at a time keeps their build times comparable.
    """
    for v in VARIANTS:
        _load_build_stats(v.id)
        while True:
            try:
                create_index(es, index_name(INDEX, v.id), dims=DIMS, index_options=v.index_options)
                break
            except Exception as e:
                variant_status[v.id].update(state="waiting for elasticsearch")
                logger.warning("%s: elasticsearch not ready (%s); retrying in 5s", index_name(INDEX, v.id), e)
                time.sleep(5)
    _manifest_ready.wait()

    states = _index_states
    states.update({v.id: {} for v in VARIANTS})
    reconciled_gen = -1
    first_seen: float | None = None  # when the buffer of chunks waiting for Elasticsearch stopped being empty
    last_pass = 0.0
    while True:
        woke = _index_wakeup.is_set()
        _index_wakeup.clear()  # before reading the manifest, so a change during the pass re-runs it
        try:
            snap = _snapshot
            if reconciled_gen != _library_generation:
                # Compare with what Elasticsearch actually holds: survives restarts
                # and deployment switches; orphan documents are removed.
                generation = _library_generation
                snap = _snapshot
                wanted = {cid for e in snap.values() for cid in e["chunk_ids"]}
                for v in VARIANTS:
                    name = index_name(INDEX, v.id)
                    present = list_ids(es, name)
                    delete_ids(es, name, present - wanted)
                    states[v.id] = {
                        c: ids for c, e in snap.items() if (ids := tuple(i for i in e["chunk_ids"] if i in present))
                    }
                    variant_status[v.id].update(index_stats(es, name))
                reconciled_gen = generation  # only once all four indexes were reconciled
                woke = True
            now = time.monotonic()
            with _stage_lock:
                staged = len(_staged)
            buffered = staged + max(len(_missing(snap, states[v.id])) for v in VARIANTS)
            if not buffered:
                first_seen = None
            elif first_seen is None:
                first_seen = now
            due = _flush_due(buffered, _stage_changed, first_seen, now)
            if due:
                _commit_staged()
                snap = _snapshot
            if due or woke or now - last_pass >= 2.0:
                last_pass = now
                _sync_all(states, snap, index=due)
                if due:
                    first_seen = None
        except Exception as e:
            logger.warning("indexing error: %s", e)
            for v in VARIANTS:
                variant_status[v.id].update(state=f"error: {e}")
            time.sleep(5)
        _index_wakeup.wait(0.5 if buffered_pending() else 2.0)


def buffered_pending() -> bool:
    """True while embedded chunks wait for a flush, so the indexer keeps checking its clock."""
    with _stage_lock:
        if _staged:
            return True
    return any(_missing(_snapshot, _index_states.get(v.id, {})) for v in VARIANTS)


class SearchRequest(BaseModel):
    query: str
    k: int = MAX_CARDS
    index: str = DEFAULT_VARIANT
    pick: Literal["best", "start"] = "best"


class ImageSearchRequest(BaseModel):
    image_b64: str
    k: int = MAX_CARDS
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
        **board.snapshot(),
        "library": {"total": status["library_total"], "done": status["library_done"]},
    }


def _expected_chunks(snap: dict, library_total: int) -> int:
    """Chunks the whole library should end up with: the known ones plus an estimate for unseen clips.

    The estimate is the average chunk count of the fully embedded clips, per clip not yet in the manifest.
    """
    known = sum(len(e["chunk_ids"]) for e in snap.values())
    complete = [e for e in snap.values() if not e.get("incomplete")]
    unseen = max(0, library_total - len(snap))
    if not complete or not unseen:
        return known
    return known + round(unseen * sum(len(e["chunk_ids"]) for e in complete) / len(complete))


@app.get("/api/status")
async def api_status():
    with _lib_lock:
        watch = str(_watch_dir)
    return {
        **status,
        "watch_dir": watch,
        "events": list(reversed(events)),
        "chunks_expected": _expected_chunks(_snapshot, status["library_total"]),
        "indexes": [
            {
                "id": v.id,
                "label": v.label,
                "storage": v.storage,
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


def _search_debug(idx: str, trace: dict, hits: list, cards: list, search_ms: float, query: dict) -> dict:
    """What the Debug tab shows about one search (the vector is abbreviated, the hits are cut)."""
    return {
        "index": idx,
        "query": query,
        "search_ms": round(search_ms, 1),
        "chunks_found": len(hits),
        "clips_shown": len(cards),
        "elasticsearch": {"request": trace.get("request"), "response": trace.get("response")},
    }


def _embedding_info(embed_ms: float) -> dict:
    return {"model": _cfg.model, "task": "retrieval.query", "dimensions": _cfg.dimensions, "ms": round(embed_ms, 1)}


def _hits_payload(hits, exclude_id: str | None = None, k: int = MAX_CARDS, pick: str = "best"):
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
        trace: dict = {}
        hits = knn_search(es, idx, vec, k=SEARCH_DEPTH, num_candidates=SEARCH_CANDIDATES, trace=trace)
        search_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        raise HTTPException(500, f"Similar search failed: {e}") from e
    cards = _hits_payload(hits, exclude_id=chunk_id, pick=pick)
    query = {"type": "chunk", "chunk_id": chunk_id, "vector": "stored with the chunk: no embedding call"}
    return {
        "hits": cards,
        "embed_ms": 0.0,
        "search_ms": search_ms,
        "qid": _remember_qvec(vec),
        "has_more": len(hits) >= SEARCH_DEPTH,
        "debug": _search_debug(idx, trace, hits, cards, search_ms, query),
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
        trace: dict = {}
        hits = knn_search(es, idx, qv, k=SEARCH_DEPTH, num_candidates=SEARCH_CANDIDATES, trace=trace)
        search_ms = (time.perf_counter() - t1) * 1000
    except Exception as e:
        raise HTTPException(500, f"Image search failed: {e}") from e
    cards = _hits_payload(hits, k=req.k, pick=req.pick)
    query = {"type": "image", "base64_chars": len(req.image_b64), "embedding": _embedding_info(embed_ms)}
    return {
        "hits": cards,
        "embed_ms": embed_ms,
        "search_ms": search_ms,
        "qid": _remember_qvec(qv),
        "has_more": len(hits) >= SEARCH_DEPTH,
        "debug": _search_debug(idx, trace, hits, cards, search_ms, query),
    }


@app.post("/api/search")
async def search(req: SearchRequest):
    idx = _index_for(req.index)
    try:
        t0 = time.perf_counter()
        qv, cached = _embed_query_text(req.query)
        embed_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        trace: dict = {}
        hits = knn_search(es, idx, qv, k=SEARCH_DEPTH, num_candidates=SEARCH_CANDIDATES, trace=trace)
        search_ms = (time.perf_counter() - t1) * 1000
    except Exception as e:
        raise HTTPException(500, f"Search failed: {e}") from e
    cards = _hits_payload(hits, k=req.k, pick=req.pick)
    query = {
        "type": "text", "text": req.query, "embedding": {**_embedding_info(embed_ms), "from_cache": cached},
    }
    return {
        "hits": cards,
        "embed_ms": embed_ms,
        "search_ms": search_ms,
        "qid": _remember_qvec(qv),
        "has_more": len(hits) >= SEARCH_DEPTH,
        "debug": _search_debug(idx, trace, hits, cards, search_ms, query),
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
            itype in ("hnsw", "int8_hnsw", "bbq_hnsw") and ram is not None and live["docs"]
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


class MoreRequest(BaseModel):
    qid: str
    clip_ids: list[str]  # clips already fetched for this query
    exclude_chunk: Optional[str] = None  # noqa: UP045
    k: int = MAX_CARDS
    index: str = DEFAULT_VARIANT
    pick: Pick = "best"


@app.post("/api/search_more")
async def search_more(req: MoreRequest):
    """The next clips of a search: the same query, leaving out the clips already fetched.

    Elasticsearch cannot ``search_after`` a kNN search, and a page of chunks would repeat the
    clips already shown anyway. A ``must_not`` filter on those clips is applied while the graph
    is searched, so each call returns the next ``SEARCH_DEPTH`` nearest chunks of *other* clips.
    The query vector comes from the cache: no embedding call.
    """
    idx = _index_for(req.index)
    vec = _qvec_cache.get(req.qid)
    if vec is None:
        raise HTTPException(410, "query expired — run the search again")
    try:
        t0 = time.perf_counter()
        trace: dict = {}
        hits = knn_search(
            es, idx, vec, k=SEARCH_DEPTH, num_candidates=SEARCH_CANDIDATES,
            must_not_clauses=[{"terms": {"clip_id": req.clip_ids}}], trace=trace,
        )
        search_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        raise HTTPException(500, f"Next results failed: {e}") from e
    cards = _hits_payload(hits, exclude_id=req.exclude_chunk, k=req.k, pick=req.pick)
    query = {
        "type": "next results",
        "excluded_clips": len(req.clip_ids),
        "vector": "cached with the query: no embedding call",
    }
    return {
        "hits": cards,
        "search_ms": search_ms,
        "has_more": len(hits) >= SEARCH_DEPTH,
        "debug": _search_debug(idx, trace, hits, cards, search_ms, query),
    }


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


_YOUTUBE_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_youtube_known: dict[str, bool] = {}  # video id → still on YouTube (only definite answers are kept)


def _on_youtube(video_id: str) -> bool | None:
    """Whether YouTube still knows this video, from its public oEmbed endpoint (None: could not tell).

    Only the video id is sent. 404 / 400 mean the video is gone or the id is not one;
    401 and 403 only mean embedding is disabled, so the video does exist.
    """
    if video_id in _youtube_known:
        return _youtube_known[video_id]
    try:
        r = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=5,
        )
    except requests.RequestException:
        return None
    if r.status_code in (200, 401, 403):
        found = True
    elif r.status_code in (400, 404):
        found = False
    else:
        return None
    _youtube_known[video_id] = found
    return found


def _youtube_url(chunk_id: str, clip_stem: str) -> str | None:
    """Watch URL at the chunk's start, when the source file is named after a live YouTube video."""
    if not _YOUTUBE_ID.fullmatch(clip_stem) or not _on_youtube(clip_stem):
        return None
    start = 0
    for entry in _snapshot.values():
        meta = entry["chunk_meta"].get(chunk_id)
        if meta:
            start = int(meta["start_sec"])
            break
    return f"https://www.youtube.com/watch?v={clip_stem}&t={start}s"


@app.get("/api/source_link/{chunk_id}")
def source_link(chunk_id: str):
    """Where the chunk's source can be watched online: ``{"url": ...}``, or null when it is only local."""
    source = Path(_locate_chunk(chunk_id)[1])
    return {"url": _youtube_url(chunk_id, source.stem)}


@app.post("/api/reveal/{chunk_id}")
async def reveal(chunk_id: str):
    src = Path(_locate_chunk(chunk_id)[1])
    if not src.exists():
        raise HTTPException(404, "source clip not found in library folder")
    _reveal_in_file_manager(src)
    return {"revealed": str(src)}


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
