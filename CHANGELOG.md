# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and this project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Up to ten windows per scene**: scenes longer than 3 s are sampled with
  `min(10, ⌊duration / 3⌋)` evenly spread windows (2 for 3–6 s scenes, which are
  split in halves) instead of at most three; the chunking version is now
  `scene-windows-v2`, so existing libraries are re-embedded. Detected scenes
  are cached per source file
- **Threaded ingestion pipeline**: chunker threads (scenes and chunks), a pool of
  embedding workers (`EMBED_WORKERS`, default 3) and a single indexer thread that
  sends the four indexes bulks of 100 (`BULK_SIZE`). The Jina client keeps one HTTP session per
  thread and honours `Retry-After` on 429. The monitor shows one line per thread,
  grouped by pool (CHUNKER, EMBED, INDEXER), with each pool's busy threads, queue
  and throughput; `/api/progress` serves the same data under `pools`
- **Pipeline panel in the web app**: a "pipeline" toggle in the status line shows the
  library bar, the clip being embedded with its chunk map and one line per thread
  grouped by pool, from `/api/progress`
- **Throughput measured while running**: the rate of each pool (monitor and web panel)
  is the work done over the last minute of *running* time; waiting for work, for a retry or
  for a free slot no longer dilutes it, and it holds steady while a pool is idle. The
  indexer is "running" only while a bulk request is out, and counts documents
- **Reveal opens YouTube**: for a source named after a YouTube id, the Reveal button checks
  the id against YouTube's oEmbed endpoint (only the id is sent) and, if the video still
  exists, opens it in a new tab at the chunk's start time; on a 404, or for any other file,
  it shows the file in its folder as before
- **Deeper searches and "Next results"**: a search looks at the 200 nearest chunks
  (`num_candidates` 400) instead of 50 and keeps one card per clip, nine shown at a time.
  A **Next results** button reveals the next nine, then asks for more: same cached query
  vector, with a `must_not` filter on the clips already fetched, applied while the graph is
  searched (`POST /api/search_more`). Long clips, which can hold half of the 200 chunks, no
  longer cut the list down to a handful of cards
- **Search as you type**: a text search starts once the field has stayed unchanged for
  300 ms (two characters at least); only the latest search may draw, the address bar is
  updated without filling the history, and an emptied field returns to the latest
  additions. Enter and Find still search at once. Query vectors are cached by text
  (256 entries), so correcting and retyping costs no embedding call
- **Debug tab**: the last search (text, image or "≈ More") with its query, how it became a
  vector, and the Elasticsearch request and response as formatted JSON, each block
  collapsible and copyable. The query vector is abbreviated and only the first ten hits
  are kept, so the response stays small
- **Streaming chunker**: a clip is planned first (scenes and windows), then each chunk
  file is written and queued for embedding right away, so the embedding pool never waits
  for a whole video. The chunkers pause only while `CHUNK_QUEUE` (default 200) chunks
  wait for a worker. Their number follows the CPU count (`CHUNK_WORKERS` overrides it);
  `CHUNK_LOOKAHEAD` is gone
- **Self-throttling embedding pool**: `EMBED_WORKERS` is now a ceiling; a rate limit
  halves the simultaneous Jina requests, which then creep back up after a streak of
  successes
- **Continuous-batching indexer**: embedded chunks are buffered and sent to the four
  indexes in full bulks (across clips) when `BULK_SIZE` are waiting, after `FLUSH_IDLE`
  seconds (default 5) without news, or after `FLUSH_MAX_AGE` seconds (default 30).
  Chunks are searchable before their video is finished; the manifest is committed once per
  flush, with a clip flagged `incomplete` until it is done
- **HNSW index in int8**: the `hnsw` index now uses `int8_hnsw` (scalar quantization: a
  quarter of the float32 RAM, raw vectors kept on disk for rescoring), and each index is
  described by its storage (`float32`, `int8`, `bit`) and its search strategy. Recreate
  `broll-hnsw` to pick up the new mapping; the local embedding cache re-fills it without
  calling Jina
- **Index cards and web polish**: index cards on several lines, with progress measured
  against the whole library (`chunks_expected`, a `≈` estimate until every video is known),
  a "clips 50 / 79" counter, video thumbnails showing the middle of the chunk, the chunk used
  by "≈ More" shown like a reference image, "clear" returning to the latest additions, and a
  fix for "More matching scenes" not collapsing
- **One folder per clip, one file per embedding**: `chunks/<clip>/` holds the
  chunk videos, the scene cache and one JSON vector per chunk, each written
  atomically as soon as Jina answers, so a stopped run resumes where it was.
  Chunk ids are now `<clip>__<scene>__<window>` (no version or fingerprint);
  `.source.json` in the folder invalidates stale chunks and embeddings. This
  replaces the global `.embed_cache.json`
- **Resilient embedding**: a chunk rejected by Jina is requeued at the end of
  the clip's queue; chunks that succeed are indexed immediately, and the clip is
  retried with a growing pause until the missing chunks are embedded
- **Concise ingestion logs**: one INFO line per embedded chunk
  (`[n/total] Embedded chunk x/c of scene s/S in …`); everything else, including
  the Elasticsearch client and access logs, moved to DEBUG
- **`start.sh`**: starts Elasticsearch (Docker), backend and frontend and opens
  the browser; `--clean` deletes the Omnishot indexes (`<BROLL_INDEX>-*`) on the
  configured cluster, local or Cloud, without touching anything else

- **Four index flavours side by side**: the same chunks are now indexed into
  `<BROLL_INDEX>-flat` (brute-force float32), `-hnsw` (float32 HNSW), `-bbq`
  (`bbq_hnsw`) and `-diskbbq` (`bbq_disk`). Chunking and embedding run once
  and are shared; one worker per index copies the vectors, so each has its own
  progress bar, build time and on-disk size in the UI
- **Index picker**: click a card to choose the index used for searches (text,
  image, similar, scene expansion); the last search latency is kept per index
  for comparison. Search endpoints accept an `index` parameter
  (`flat`, `hnsw`, `bbq`, `diskbbq`)

- **Scene pick toggle**: per clip, show either the best-scoring scene or the
  earliest matching scene ("scene start"); cards stay ranked by best score
  (`pick=best|start` on the search endpoints)
- **Compare mode**: one button runs the same query on all four indexes and
  shows median latency, recall@10 against the exact brute-force scan, and each
  index's top hits (`POST /api/compare`)
- **Stats page**: disk, off-heap RAM (from `_stats` dense_vector file sizes),
  JVM heap and build time per index, projected to 1M / 10M / 100M vectors
  from this corpus or from the Elastic sizing formulas (`GET /api/stats`)

### Changed

- The manifest now stores chunk metadata, and `/api/recent`, `/api/clip` and
  `/api/reveal` read it instead of Elasticsearch. Existing libraries migrate
  automatically from cached embeddings (the old single `broll` index is left
  untouched); `scripts/ingest.py` fills all four indexes

## [0.1.2] - 2026-07-23

### Added

- **Sibling scene expansion**: search results still show one card per clip,
  but now display "N more matching scenes" with an expander that reveals all
  of that clip's matching scenes, ranked against the original query
  (`POST /api/clip_matches`, powered by a cached query vector — no extra
  embedding API calls)
- **Lightbox player**: click any clip preview (results, home page, or
  expanded scenes) to open a large popup player with native controls
- **Elasticsearch deployment portability**: run against local Docker,
  managed Elastic Cloud (`ES_URL` or new `ES_CLOUD_ID`), or Elastic Cloud
  Serverless. On startup the app reconciles the local manifest with the
  connected cluster and re-indexes missing clips automatically, using a
  persistent embed cache (`chunks/.embed_cache.json`) so switching
  deployments never re-pays the embedding API
- `/api/health` now reports the connected deployment (flavor, version,
  cluster name)

### Changed

- Dependency updates across the board (elasticsearch, fastapi, python-dotenv,
  httpx, ruff, vite 8, GitHub Actions); Dependabot now opens one grouped PR
  per ecosystem

## [0.1.1] - 2026-07-23

### Added

- Indexing progress bar showing the current file and queue position
  (e.g. "indexing clip.mp4 · 3 of 7"), with an expandable event log
- Home page shows the most recently indexed clips ("Latest additions"),
  auto-refreshing as new footage finishes, via a new `GET /api/recent` endpoint
- Upload-date badges on home-page clips
- Browser history navigation: searches and similar-clip views get URLs
  (`?q=…`, `?similar=…`), back/forward buttons work, and clicking the
  omnishot logo returns home

### Changed

- Project renamed from `omnishot-ts` to `omnishot`; the upstream benchmark
  repo now lives at `omnishot-benchmark`
- **Default Elasticsearch index renamed `broll-demo` → `broll`** and the
  watcher manifest renamed `.demo_manifest.json` → `.manifest.json`. Existing
  setups re-ingest on next start, or set `BROLL_INDEX=broll-demo` in `.env`
  to keep the old index

### Fixed

- Status no longer stays stuck on "indexing" after the last clip finishes
  (the watcher never reset its state once the ingest queue drained)
- Log toggle button now vertically aligned with the status line

## [0.1.0] - 2026-07-23

### Added

- Folder-watch ingest: drop videos in a linked library folder → scene-chunked
  (PySceneDetect), embedded (Jina v5-omni-small), indexed (Elasticsearch HNSW)
- Search by text description, by uploaded/dropped reference image, and
  "more like this" via stored vectors
- Reveal-in-file-manager for source clips (macOS / Windows / Linux)
- Library folder picker (native OS dialog) with corpus rebuild on switch
- Lightweight download scripts (Pexels, YouTube) and batch ingest CLI
- Vite + TypeScript frontend; FastAPI backend
- One-command full-stack startup via Docker Compose
- `/api/health` endpoint; graceful wait for Elasticsearch on startup
- CI (lint, tests, frontend build, Docker build) and Dependabot
