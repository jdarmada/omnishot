# omnishot

[![CI](https://github.com/jdarmada/omnishot/actions/workflows/ci.yml/badge.svg)](https://github.com/jdarmada/omnishot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Multimodal Media search: link any folder of footage, search by text or image, jump to the source clip in your file manager.

Python FastAPI backend + TypeScript (Vite) frontend. Embeddings via [jina-embeddings-v5-omni-small](https://huggingface.co/jinaai/jina-embeddings-v5-omni-small); kNN via **Elasticsearch**, with the same vectors indexed four ways (brute-force float32, HNSW, BBQ, DiskBBQ) so you can compare them.

## Architecture

![Architecture](https://github.com/user-attachments/assets/eb7bb7b5-1b5b-416d-9490-172aba6a6733)

## Quick start (Docker)

```bash
git clone https://github.com/jdarmada/omnishot
cd omnishot
cp .env.example .env      # set JINA_API_KEY (free key at jina.ai)
docker compose up -d
```

Open <http://localhost:8001> and drop video files into `./clips`.

> Docker mode watches the mounted `./clips` folder. The native folder picker
> and Reveal button need the backend running directly on your machine — see
> [Run the app](#run-the-app) below for the local setup.

```text
omnishot/
├── backend/
│   ├── app.py              # FastAPI: library watch + search APIs
│   ├── requirements.txt
│   └── lib/                # chunk → embed → index helpers
├── frontend/               # Vite + TypeScript UI
├── scripts/
│   ├── download_pexels.py  # stock footage (needs PEXELS_API_KEY)
│   ├── download_youtube.py # longer clips via yt-dlp
│   └── ingest.py           # one-shot batch ingest
├── docker-compose.yml      # local Elasticsearch 9.x
└── .env.example
```

## Data Layout

| What | Where | Who owns it |
|------|-------|-------------|
| Source videos (your library) | Any folder you link | You — add/delete in Finder |
| Scene chunks + embeddings | `./chunks` + Elasticsearch | App (derived; safe to wipe) |
| Default starter folder | `./clips` | Convenience default until you change it |

---

## Prerequisites

- **Python 3.9+**
- **Node.js 18+** (frontend)
- **ffmpeg** (chunking + proxy compression)

  ```bash
  # macOS
  brew install ffmpeg

  # Ubuntu / Debian
  sudo apt-get install ffmpeg
  ```

- **Docker Desktop** (recommended for local Elasticsearch)
- A free **[Jina API key](https://jina.ai)**

---

## Setup

```bash
git clone https://github.com/jdarmada/omnishot
cd omnishot

# Python
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt

# Frontend
cd frontend && npm install && cd ..

# Config
cp .env.example .env
# edit .env — at minimum set JINA_API_KEY
```

| Variable | Required | Description |
|---|---|---|
| `JINA_API_KEY` | Yes | Embeddings for ingest + search |
| `ES_URL` | Yes* | Elasticsearch endpoint URL (any deployment type) |
| `ES_CLOUD_ID` | No* | Alternative to `ES_URL` for managed Elastic Cloud |
| `ES_API_KEY` | No | Required for Cloud and Serverless; blank for local Docker |
| `PEXELS_API_KEY` | No | Only for `download_pexels.py` |
| `WATCH_DIR` | No | Initial library folder (default `./clips`) |
| `CHUNKS_DIR` | No | Scene chunk output (default `./chunks`) |
| `BROLL_INDEX` | No | ES index name prefix (default `broll` → `broll-flat`, `broll-hnsw`, `broll-bbq`, `broll-diskbbq`) |

\* Set either `ES_URL` or `ES_CLOUD_ID`. The linked library path is persisted in `chunks/.library.json` after you change it in the UI.

---

## Comparing index types

Chunking and embedding happen once. Each chunk is then indexed into four
indices, one `dense_vector` flavour each (1024-d, cosine, one shard):

| Index | `index_options.type` | What it shows |
|---|---|---|
| `broll-flat` | `flat` | Exact float32 scan: the accuracy and latency baseline |
| `broll-hnsw` | `hnsw` | Approximate graph search on float32 |
| `broll-bbq` | `bbq_hnsw` | Better Binary Quantization: ~32× smaller vectors in RAM |
| `broll-diskbbq` | `bbq_disk` | BBQ clusters read from disk: minimal RAM footprint |

The UI shows one progress bar per index (chunks indexed, cumulative build
time, on-disk size). Click a card to search that index; the last search
latency is displayed per card. **Compare** runs the current query on all four indices (median of 3 runs after
a warm-up) and reports latency plus recall@10 against the exact brute-force
scan. The **Stats** page shows disk, off-heap RAM and build time per index and
projects them to 1M, 10M and 100M vectors. Vectors are memory-mapped, so what
you size for is off-heap RAM (OS page cache); the JVM heap barely grows with
the number of vectors. A search looks at the 200 nearest chunks and shows one card per clip, nine at a time;
**Next results** reveals the next nine and, once those are used up, asks Elasticsearch for the clips
after them (same query vector, with a `must_not` filter on the clips already fetched: `search_after`
does not apply to a kNN search, and a page of chunks would repeat clips). Typing searches as you go (300 ms after the last keystroke). The **Debug** tab shows the last search's
Elasticsearch request and response as formatted JSON (query vector abbreviated).

The **Per clip show** toggle picks which scene represents each clip in the
results: the best-scoring one, or the earliest matching one in the source.

Note that quantized indices still keep the
original float32 vectors on disk for rescoring, so the gain is mostly in
**memory** and latency at scale, not in disk size. `bbq_disk` needs
Elasticsearch 9.2 or later and an **Enterprise (or trial) license**: the
bundled `docker-compose.yml` starts Elasticsearch with a 30-day trial. The
trial is granted when the cluster is created, so an existing `es-data` volume
keeps its current license; recreate it with `docker compose down -v` (this
deletes the indexed data, embeddings stay cached in `chunks/`). The compose file
also relaxes the disk watermarks (93 / 95 / 97 %) for development.

---

## Choosing an Elasticsearch deployment

The app runs unchanged against local Docker, a managed Elastic Cloud
deployment, or Elastic Cloud Serverless — pick one in `.env`.

### Local Docker (default)

```bash
docker compose up -d elasticsearch
curl http://localhost:9200   # should return cluster info
```

```dotenv
ES_URL=http://localhost:9200
ES_API_KEY=
```

Security is disabled in the compose file and the port binds to localhost
only, so no key is needed.

### Elastic Cloud (managed)

From your deployment page, copy the Elasticsearch endpoint and
[create an API key](https://www.elastic.co/guide/en/kibana/current/api-keys.html):

```dotenv
ES_URL=https://my-deployment.es.us-west1.gcp.cloud.es.io:443
ES_API_KEY=<your key>
```

Or use the deployment's **Cloud ID** instead of the URL:

```dotenv
ES_CLOUD_ID=my-deployment:dXMtd2VzdDEuZ2NwLi4u
ES_API_KEY=<your key>
```

### Elastic Cloud Serverless

From your project's overview page, copy the Elasticsearch endpoint and
create an API key:

```dotenv
ES_URL=https://my-project-abc123.es.us-east-1.aws.elastic.cloud:443
ES_API_KEY=<your key>
```

Everything this app uses (kNN, aggregations, bulk indexing) is supported on
Serverless; index sizing and shard tuning are managed for you.

### Switching between deployments

Edit `.env` and restart the backend — that's it. On startup the app checks
which of your clips exist in the connected cluster and automatically
re-indexes any that are missing (in each of the four indices), reusing cached embeddings from
the per-chunk files in `chunks/<clip>/`, so **moving between deployments never re-pays
the embedding API**. Your old cluster's data is left untouched (delete its
index manually if you're done with it).

Verify what you're connected to at any time:

```bash
curl -s localhost:8001/api/health
# → {"elasticsearch": true, "deployment": {"flavor": "default", "version": "9.4.3", ...}}
# flavor is "serverless" on Serverless
```

---

## Run the app

**Terminal 1 — backend** (from repo root, venv active):

```bash
uvicorn backend.app:app --reload --port 8001
```

**Terminal 2 — frontend**:

```bash
cd frontend && npm run dev
```

Open **http://localhost:5173**.

### Link a library folder

1. Click **Change folder…** — a native OS dialog opens on the machine running the backend
2. Pick any folder of `.mp4` / `.mov` / `.mkv` / `.webm` footage
3. The app indexes that folder (and subfolders). Switching folders clears the previous search corpus and rebuilds from the new path

**Add clips:** copy or save videos into the linked folder.  
**Remove from search:** move or delete the file in the file manager — the watcher drops it from Elasticsearch within a few seconds.

You can also set the path via API without the dialog:

```bash
curl -X POST http://localhost:8001/api/library \
  -H 'Content-Type: application/json' \
  -d '{"path":"/Users/you/Movies/B-roll"}'
```

### What you can do in the UI

- **Text search** — describe the shot visually
- **Image search** — click **Image** to upload a reference, or drag one onto the search bar
- **≈ More** — find visually similar clips (reuses the stored vector, no Jina call)
- **Reveal** — open the source file in Finder / Explorer / file manager (the original in your library). For a video named after a YouTube id that still exists on YouTube (checked with its public oEmbed endpoint; only the id is sent), it opens the video in a new tab at the chunk's start time instead

### Production-style (single port)

```bash
cd frontend && npm run build && cd ..
uvicorn backend.app:app --port 8001
```

Then open <http://localhost:8001> (backend serves `frontend/dist`).

---

## Download sample videos

Point downloads at your library folder (or at `./clips`, then **Change folder…** to that path).

### Option A: Pexels (short stock clips)

Needs `PEXELS_API_KEY` in `.env`.

```bash
python scripts/download_pexels.py --out ./clips --total 50
python scripts/download_pexels.py --out ~/Movies/B-roll --total 30 --categories nature urban
```

### Option B: YouTube (longer clips, more scenes each)

```bash
python scripts/download_youtube.py --out ./clips --total 20
python scripts/download_youtube.py --out ~/Movies/B-roll --categories nature animals
```

#### Custom YouTube themes

A theme is a nonempty JSON object mapping category names (letters, numbers,
underscores or hyphens) to nonempty lists of search queries. Copy
`themes/snow.json` to prepare another theme without editing Python.
Without `--theme`, the original categories remain available.

Preview all selected queries without installing dependencies, downloading videos
or changing files:

```bash
python3 scripts/download_youtube.py --theme themes/snow.json --out ./clips/snow --total 12 --dry-run
```

Install the download dependencies (`python3 -m pip install 'yt-dlp[default]' python-dotenv`).
YouTube challenge solving also needs Node.js 22+ or Deno 2.3+ on `PATH`;
the downloader enables both runtimes and lets yt-dlp choose an available one.
Then run:

```bash
python3 scripts/download_youtube.py --theme themes/snow.json --out ./clips/snow --total 12 \
  --min-duration 10 --max-duration 600
```

Select individual categories with `--categories ski snowboard`. Durations are in
seconds; defaults remain 120–1200. `--total` includes IDs already recorded in the
output folder's checkpoint. Remaining downloads are divided across categories;
`--per-category` optionally sets an explicit cap. The target may not be reached
if searches return duplicates, unavailable videos or too few eligible results.
Failed searches with no completed downloads can be retried on the next run.

No YouTube API key, Pexels key or Jina key is needed to download videos.
YouTube access and `yt-dlp` are required; search results can change over time.
When the app watches `./clips`, videos in `./clips/snow` are indexed recursively
alongside other clips. Indexing and text search still require the app's Jina key
and Elasticsearch connection.

#### Optional YouTube authentication

If YouTube requests sign-in, opt in to using a browser where you are already
signed in to YouTube. For a small first download with Chrome:

```bash
python scripts/download_youtube.py --theme themes/snow.json \
  --categories bronzes-nathalie --out ./clips/bronzes --total 1 \
  --min-duration 5 --max-duration 600 --cookies-from-browser chrome
```

Replace `chrome` with `firefox` for Firefox. Only simple browser names are
accepted; see `--help` for the supported list. On macOS, the browser's cookie
decryption may prompt for Keychain access.

To save this choice in `.env`, configure only one of these alternatives:

```dotenv
YOUTUBE_COOKIES_FROM_BROWSER=chrome
YOUTUBE_COOKIES_FILE=
```

Alternatively, use an existing Netscape-format cookie file outside the repository:

```dotenv
YOUTUBE_COOKIES_FROM_BROWSER=
YOUTUBE_COOKIES_FILE=/path/outside/repo/youtube-cookies.txt
```

The file alternative is also available as
`--cookies /path/outside/repo/youtube-cookies.txt`. Cookie files contain session
credentials: keep them outside the repository and do not share them. Explicit
CLI authentication overrides both `.env` settings; existing environment variables
take precedence over `.env`. No browser session is read unless authentication is
configured, and `--dry-run` does not load `.env` or access cookies. The downloader
lets yt-dlp choose its default YouTube clients for both anonymous and authenticated
downloads.

See the [yt-dlp cookie documentation](https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp)
for details. Authentication does not guarantee that YouTube will accept a request.

Both scripts checkpoint progress so interrupted runs resume cleanly. If yt-dlp
hits 403s, update the downloader and its challenge-solving components:

```bash
python -m pip install -U 'yt-dlp[default]' python-dotenv
```

If YouTube reports `Requested format is not available`, inspect the preceding
warnings. A message such as `n challenge solving failed` and a list containing
only storyboard images can indicate missing challenge-solving components or a
JavaScript runtime. Install the default extras with the command above and ensure
Node.js 22+ or Deno 2.3+ is on `PATH`. The downloader keeps its 720p limit; changing
the format selector does not fix a failed challenge solver. See the
[yt-dlp EJS documentation](https://github.com/yt-dlp/yt-dlp/wiki/EJS).
This setup does not resolve a separate authentication request by itself.

---

## Batch ingest (optional preload)

For a large folder before opening the UI:

```bash
python scripts/ingest.py --clips ~/Movies/B-roll --cache ./chunks/.embed_cache.json
```

Then set the same path as the library (UI or `POST /api/library`) so the watcher does not re-embed files already in the manifest.

---

## How it works

```text
library folder  →  scene chunk (PySceneDetect)  →  640px proxy  →  Jina embed
                                                                →  Elasticsearch kNN
```

Membership follows the filesystem: files in the linked folder are searchable; files removed from it leave the corpus. Chunk files under `./chunks` are app-owned derivatives.

Each detected shot produces up to ten indexed windows, each no longer than
three seconds. Windows never overlap. A shot of three seconds or less is kept
whole; a longer one yields `min(10, max(2, ⌊duration / 3⌋))` windows of
`min(3, duration / n)` seconds spread evenly from its first to its last instant,
and the gaps between them are skipped. Timestamps refer to these windows in the
original video, rather than to the entire shot.

- A 3-second shot produces `[0, 3]`.
- A 4-second shot produces `[0, 2]`, `[2, 4]`.
- A 6.5-second shot produces `[0, 3]`, `[3.5, 6.5]` (0.5 s skipped).
- A 9.6-second shot produces `[0, 3]`, `[3.3, 6.3]`, `[6.6, 9.6]` (2 × 0.3 s skipped).
- A shot of 30 seconds or more produces ten 3-second windows.

Each clip gets its own folder under `./chunks`:

```
chunks/pzynLgMWqKI/
  .source.json                           # size + mtime of the source, chunking version
  .scenes.json                           # detected scenes (a retry skips detection)
  pzynLgMWqKI__001__00.mp4               # window 0 of scene 1 (0-based ids)
  pzynLgMWqKI__001__00.json              # its Jina vector, written the moment Jina answers
```

Each vector is its own atomically written file, so stopping the backend never
loses an embedding already paid for, and `ls chunks/<clip>/*.json | wc -l` shows
how far a clip got. Deleting a clip's folder is enough to re-embed it.

Window files are re-encoded for accurate cuts, including cuts between source
keyframes. Jina still receives a silent 640px proxy of each window.
Remainders containing no source frame (possible at fractional frame rates) are
omitted. Window IDs are `<clip>__<scene>__<window>`; the folder's `.source.json`
(source size and modification time, chunking version) is what invalidates them: if
the source file or the chunking version changes, the whole folder is dropped and
rebuilt, including after an interrupted import. Two library files with the same
name would share a folder, so the second one is refused with a clear error.

**Existing libraries:** restart the backend to apply the new chunking strategy.
The watcher automatically rebuilds legacy scene documents and their embeddings;
this can require several times as many Jina requests for long shots. New IDs
prevent reuse of embeddings from the previous full-shot strategy. For batch
imports, rerun the ingest command above with the same chunks directory and index;
obsolete documents are removed after a clip's replacement windows are indexed
successfully.

**Failed embeddings:** a window rejected by Jina goes back to the end of the
clip's queue (3 attempts per pass). Windows that still fail stay pending, but
every embedded window is indexed right away; the clip is retried later with a
growing pause (10 s, 30 s, 2 min, 5 min) and only the missing windows are sent
to Jina. In batch imports (`scripts/ingest.py`), incomplete embeddings leave the
previous manifest entry intact.
Candidate document IDs are recorded as pending before indexing, so retries and
library removals can also clean up partially committed requests.

### Ingestion pipeline

Clips flow through three stages, each on its own thread(s):

```
scanner ─▶ chunkers (CPU/4)  ─▶ embedding pool (≤ 3)  ─▶ indexer (1 thread)
           scenes, then each     proxy + Jina, one chunk   buffer → bulks of 100
           chunk file as cut     per request, self-throttled  to the 4 indexes
```

- **Chunkers** plan a clip (scenes and windows), then write its chunk files one by one;
  each chunk is queued for embedding as soon as its file exists, so the pool never waits
  for a whole video. They pause while `CHUNK_QUEUE` (default 200) chunks are already
  waiting, which bounds disk and CPU use. Their number follows the CPU count
  (`cores / 4`, 1 to 4); `CHUNK_WORKERS` overrides it.
- **Embedding pool**: `EMBED_WORKERS` (default 3) is the *ceiling* of parallel Jina
  requests, not a CPU matter. On a rate limit (HTTP 429, after the retries that honour
  `Retry-After`) the number of simultaneous requests is halved, then it creeps back up
  after a streak of successes. A chunk that fails goes back to the end of the queue.
- **Indexer** buffers the embedded chunks and sends them to the four indexes when
  `BULK_SIZE` (default 100) are waiting, when nothing new arrived for `FLUSH_IDLE`
  seconds (default 5), or when the oldest has waited `FLUSH_MAX_AGE` seconds (default 30).
  A bulk can span several clips, so chunks become searchable before their video is done.
  The manifest is committed once per flush; a clip still being embedded is flagged
  `incomplete`, so a stopped backend resumes it from the cached vectors.

Switching the library cancels the work in flight.

The web app shows the same thing: the **pipeline ▾** button in the status line opens a
panel (polled every second while open) with the library bar, the clip being embedded
with its chunk map, and one line per thread grouped by pool.

### Live monitor

`./start.sh` shows a live panel above the backend's warnings: a library bar (one step per
video, 80 at most), then one block per pool, with one line per thread:

```
EMBED    ▕███▏ 3/3   queue ███████░░░ 27 chunks · 2.4 chunks/s ⚠️
  embed-1 ▶ pzynLgMWqKI.mp4 · scene 12/40 · chunk 3/5                         1.2s
  embed-3 ⏸ pzynLgMWqKI.mp4 · scene 9/40 · chunk 2/2 · retry 2/3 in 4s (429)  3.0s
INDEXER  ▕░▏ 0/1   queue ░░░░░░░░░░ 0 clips
  indexer 💤 last: tJf9dQhYc3Q.mp4  flat ✓ hnsw ✓ bbq ✓ diskbbq ✓  12s ago
```

`▶` is working (green), `⏸` waiting before a retry (yellow), `💤` idle, `❌` error (red). The
glyph carries the meaning, so the panel stays readable with `NO_COLOR=1`. The queue bar is
scaled on the longest queue seen since it was last empty, which shows which stage is the
bottleneck. Below come the current video's bars and its chunk map. The same data is served
by `GET /api/progress` (`pools`).

### Ingestion logs

The interface shows one compact summary per successfully indexed video: shot
count, window count, counts by position (`full`, `start`, `middle`, `end`), and
the total duration selected for indexing. `full` means a single window covers
the entire short shot. Duration counts selected intervals, not proxy file sizes
or the duration of the whole source video.

At the default `INFO` level, backend and batch-import logs also show each shot's
original timestamps, every selected window and its position, and the unselected
duration. For example:

```text
ski.mp4 · Shot 03 · 00:24.000 → 00:36.000 · duration 12s
ski.mp4 · Shot 03 · start · 00:24.000 → 00:27.000 · 3s
ski.mp4 · Shot 03 · middle · 00:28.500 → 00:31.500 · 3s
ski.mp4 · Shot 03 · end · 00:33.000 → 00:36.000 · 3s
ski.mp4 · Shot 03 · skipped: 3s
```

Set `OMNISHOT_LOG_LEVEL=DEBUG` in `.env` to additionally trace proxy preparation,
new or cached embeddings, and successful indexing per window. Embedding errors
identify the window and indicate that a retry is pending. With Docker, apply
code or configuration changes using `docker compose up -d --build app`, then
follow output with `docker compose logs -f app`. Existing current-version clips
are not reindexed solely to display the new logs.

---

## Security

This is a **local tool** — it opens file dialogs and your file manager on the
machine running the backend, and it has no authentication. It binds to
`127.0.0.1` by default. **Do not expose it to the public internet.** See
[SECURITY.md](SECURITY.md) for the full threat model and how to report
vulnerabilities.

---

## Contributing

Dev setup, test commands, and extension points (including how to swap in a
different embedding provider) are in [CONTRIBUTING.md](CONTRIBUTING.md).
Releases are tracked in [CHANGELOG.md](CHANGELOG.md).

```bash
pytest                        # backend tests — no ES or API keys needed
ruff check .                  # Python lint
cd frontend && npm run lint   # TypeScript lint
```

---

## Troubleshooting

- **`Connection refused` on port 9200** — Docker isn't running, or ES is still starting. Wait ~15s after `docker compose up -d`.
- **`compatible-with` version error** — Install an ES 9.x client: `pip install "elasticsearch>=9.0.0"`.
- **Backend offline in the UI** — Confirm uvicorn is on port 8001; Vite proxies `/api` there.
- **Change folder… does nothing** — The dialog runs on the **server** host (same machine as uvicorn). On Linux install `zenity` or `kdialog`. Cancelled dialogs are ignored.
- **Reveal does nothing on Linux** — Opens the parent folder via `xdg-open` (macOS uses Finder `open -R`, Windows uses Explorer `/select`).
