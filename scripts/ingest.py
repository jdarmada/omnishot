"""
Lightweight batch ingest: clips → scene chunks → Jina embed → Elasticsearch.

Chunking and embedding happen once; the vectors are then indexed into every
index flavour (<index>-flat, -hnsw, -bbq, -diskbbq) so they can be compared.

Use this to preload a folder. The live app also auto-ingests anything dropped
into WATCH_DIR; this script is for one-shot corpus builds.

Usage:
    python scripts/ingest.py --clips ./clips
    python scripts/ingest.py --clips ./clips --cache ./chunks/.embed_cache.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env")

from lib.chunk_video import CHUNKING_VERSION, chunk_video  # noqa: E402
from lib.embed_jina import EmbedConfig, JinaClient  # noqa: E402
from lib.index_elastic import (  # noqa: E402
    VARIANTS,
    ChunkDoc,
    bulk_index,
    create_index,
    delete_ids,
    es_client,
    index_name,
)
from lib.ingest_logging import window_description, window_summary  # noqa: E402
from lib.video_proxy import make_video_input  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
INDEX_DEFAULT = "broll"
logger = logging.getLogger("omnishot")


def discover_clips(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def load_cache(path: Path | None) -> dict[str, list[float]]:
    if path and path.exists():
        return json.loads(path.read_text())
    return {}


def save_cache(path: Path, cache: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache))


def clip_key(p: Path) -> str:
    st = p.stat()
    return f"{p.name}:{st.st_size}:{st.st_mtime_ns}"


def load_watch_manifest(chunks_dir: Path) -> dict:
    p = chunks_dir / ".manifest.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


def save_watch_manifest(chunks_dir: Path, manifest: dict) -> None:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    (chunks_dir / ".manifest.json").write_text(json.dumps(manifest))


def remove_obsolete_chunks(es, indexes: list[str], previous: dict, docs: list[ChunkDoc], chunks_dir: Path) -> None:
    """Remove replaced documents and app-owned files after their replacements succeed."""
    retained = {doc.chunk_id for doc in docs}
    obsolete = set(previous.get("chunk_ids", [])) - retained
    for index in indexes:
        delete_ids(es, index, obsolete)
    for chunk_id in obsolete:
        path = previous.get("chunk_paths", {}).get(chunk_id)
        if path:
            file = Path(path)
            if chunks_dir.resolve() in file.resolve().parents:
                file.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-ingest video clips into ES")
    ap.add_argument("--clips", type=Path, required=True, help="Folder of source videos")
    ap.add_argument("--chunks-dir", type=Path, default=Path("./chunks"))
    ap.add_argument("--index", default=INDEX_DEFAULT, help="Index name prefix (one index per flavour)")
    ap.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Optional embed cache JSON (skips Jina on re-runs)",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    logger.setLevel(os.environ.get("OMNISHOT_LOG_LEVEL", "INFO").upper())

    clips = discover_clips(args.clips)
    if not clips:
        print(f"No videos found in {args.clips}")
        sys.exit(1)

    es = es_client()
    jina = JinaClient()
    cfg = EmbedConfig()
    indexes = [index_name(args.index, v.id) for v in VARIANTS]
    for v, name in zip(VARIANTS, indexes, strict=True):
        create_index(es, name, dims=1024, index_options=v.index_options)
    cache = load_cache(args.cache)
    manifest = load_watch_manifest(args.chunks_dir)

    print(f"Ingesting {len(clips)} clips → indexes {', '.join(indexes)}")
    total_chunks = 0

    for clip in tqdm(clips, desc="clips"):
        try:
            rel = str(clip.resolve().relative_to(args.clips.resolve()))
        except ValueError:
            rel = clip.name
        previous = manifest.get(rel, {})
        if (previous.get("key") != clip_key(clip)
                or previous.get("chunking_version") != CHUNKING_VERSION):
            # Failed attempts may have cached new windows absent from the manifest.
            stale_ids = set(previous.get("chunk_ids", [])) | {
                chunk_id for chunk_id in cache
                if re.fullmatch(rf"{re.escape(clip.stem)}__\d+__\d+", chunk_id)
            }
            for chunk_id in stale_ids:
                cache.pop(chunk_id, None)
        chunks = chunk_video(clip, args.chunks_dir)
        docs: list[ChunkDoc] = []
        for c in chunks:
            description = window_description(c)
            if c.chunk_id in cache:
                vec = cache[c.chunk_id]
                logger.debug("%s · %s · embedding cached", rel, description)
            else:
                try:
                    inp = make_video_input(c.path)
                    logger.debug("%s · %s · proxy ready", rel, description)
                    [vec] = jina.embed([inp], task="retrieval.passage", config=cfg)
                    logger.debug("%s · %s · embedding ready", rel, description)
                    cache[c.chunk_id] = vec
                    if args.cache:
                        save_cache(args.cache, cache)
                except Exception as e:
                    logger.warning("%s · %s · embedding failed · retry pending: %s", rel, description, e)
                    continue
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
                    uploader="ingest",
                    tags=[],
                    transcript=None,
                    embedding=vec,
                )
            )
        if docs and len(docs) == len(chunks):
            # A bulk request can commit a subset before failing or timing out, so
            # record every candidate ID as pending before touching any index.
            chunk_meta = {
                d.chunk_id: {
                    "clip_id": d.clip_id,
                    "start_sec": d.start_sec,
                    "end_sec": d.end_sec,
                    "duration": d.duration,
                    "strategy": d.strategy,
                    "uploaded_at": d.uploaded_at,
                }
                for d in docs
            }
            manifest[rel] = {
                "key": clip_key(clip),
                "chunking_version": f"{CHUNKING_VERSION}:pending",
                "source": str(clip.resolve()),
                "chunk_ids": sorted(set(previous.get("chunk_ids", [])) | {d.chunk_id for d in docs}),
                "chunk_paths": {**previous.get("chunk_paths", {}), **{d.chunk_id: d.path for d in docs}},
            }
            save_watch_manifest(args.chunks_dir, manifest)
            complete = True
            for name in indexes:
                if bulk_index(es, name, docs) != len(docs):
                    print(f"  Incomplete indexing of {clip.name} into {name}; keeping pending IDs for retry.")
                    complete = False
            if not complete:
                continue
            remove_obsolete_chunks(es, indexes, previous, docs, args.chunks_dir)
            total_chunks += len(docs)
            manifest[rel] = {
                "key": clip_key(clip),
                "chunking_version": CHUNKING_VERSION,
                "source": str(clip.resolve()),
                "chunk_ids": [d.chunk_id for d in docs],
                "chunk_paths": {d.chunk_id: d.path for d in docs},
                "chunk_meta": chunk_meta,
            }
            save_watch_manifest(args.chunks_dir, manifest)
            for c in chunks:
                logger.debug("%s · %s · indexed", rel, window_description(c))
            logger.info("%s → %s", rel, window_summary(chunks))
        else:
            print(f"  Incomplete embeddings for {clip.name}; keeping the previous manifest for retry.")
    if args.cache:
        save_cache(args.cache, cache)

    for name in indexes:
        es.indices.refresh(index=name)
    print(f"Done. Indexed {total_chunks} chunks into {len(indexes)} indexes.")
    print(f"Watcher manifest updated at {args.chunks_dir / '.manifest.json'}")


if __name__ == "__main__":
    main()
