import "./style.css";
import { renderDebug } from "./debug";
import { fetchProgress, renderPipeline } from "./pipeline";
import {
  compareIndexes,
  fetchClipMatches,
  fetchRecent,
  fetchStats,
  fetchStatus,
  getPick,
  getSelectedIndex,
  pickAndSetLibrary,
  fetchSourceLink,
  revealClip,
  searchImage,
  searchMore,
  searchSimilar,
  searchText,
  setPick,
  setSelectedIndex,
  type CompareResponse,
  type DebugInfo,
  type Hit,
  type IndexStatus,
  type SceneMode,
  type StatsResponse,
} from "./api";

const $ = <T extends HTMLElement>(id: string) => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing`);
  return el as T;
};

const qInput = $<HTMLInputElement>("q");
const goBtn = $<HTMLButtonElement>("go");
const uploadImageBtn = $<HTMLButtonElement>("upload-image");
const imageFileInput = $<HTMLInputElement>("image-file");
const changeFolderBtn = $<HTMLButtonElement>("change-folder");
const libPath = $("lib-path");
const grid = $("grid");
const gridHeader = $("grid-header");
const empty = $("empty");
const eventsEl = $("events");
const logToggle = $<HTMLButtonElement>("log-toggle");
const pipelineEl = $("pipeline");
const pipelineToggle = $<HTMLButtonElement>("pipeline-toggle");
const indexesEl = $("indexes");
const compareBtn = $<HTMLButtonElement>("compare-btn");
const compareEl = $("compare");
const searchView = $("search-view");
const statsView = $("stats-view");
const debugView = $("debug-view");
const showMore = $<HTMLButtonElement>("show-more");
const queryChip = $("querychip");
const qImg = $<HTMLImageElement>("qimg");
const qVideo = $<HTMLVideoElement>("qvideo");
const qLabel = $("qlabel");
const searchRow = $("searchrow");
const latEl = $("s-lat");
const playerModal = $("player-modal");
const playerVideo = $<HTMLVideoElement>("player-video");
const playerTitle = $("player-title");
const playerTimecode = $("player-timecode");

let imageB64: string | null = null;
let mode: "recent" | "search" = "recent";
let lastChunks = -1;
let logOpen = false;
let lastQid: string | null = null;
// Last search latency per index, so the cards can be compared side by side.
const lastSearchMs: Record<string, number> = {};
let lastIndexes: IndexStatus[] = [];
let lastExpected = 0;
let lastDebug: DebugInfo | null = null;
let pendingHits: Hit[] = []; // results not shown yet ("Show more")
let shownCount = 0;
let moreAvailable = false; // Elasticsearch may hold further clips for this query
let moreExcludeChunk: string | null = null;
const PAGE = 9;

const EMPTY_DEFAULT = "Link a folder of footage to get started.";
const EMPTY_DEFAULT_HINT =
  "Use Change folder… or drop videos into the library path above, then describe the shot you need.";

function shortenPath(path: string): string {
  const parts = path.replace(/\\/g, "/").split("/").filter(Boolean);
  if (parts.length <= 3) return path;
  return `…/${parts.slice(-3).join("/")}`;
}

function tc(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

const MONTHS = [
  "Jan", "Feb", "Mar", "Apr", "May", "Jun",
  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

// uploaded_at is "YYYY-MM-DD"; parse manually so timezones can't shift the day
function uploadedBadge(iso?: string | null): string {
  if (!iso) return "new";
  const [, m, d] = iso.split("-").map(Number);
  if (!m || !d) return "new";
  return `uploaded ${MONTHS[m - 1]} ${d}`;
}

function pushUrl(url: string): void {
  const current = location.pathname + location.search;
  if (current !== url) history.pushState(null, "", url);
}

function openPlayer(h: Pick<Hit, "chunk_id" | "clip_id" | "start_sec" | "end_sec" | "duration">): void {
  playerTitle.textContent = h.clip_id;
  playerTimecode.innerHTML = `<b>${tc(h.start_sec)}–${tc(h.end_sec)}</b> in source · ${h.duration.toFixed(1)}s`;
  playerVideo.src = `/api/clip/${encodeURIComponent(h.chunk_id)}`;
  playerModal.hidden = false;
}

function closePlayer(): void {
  playerModal.hidden = true;
  playerVideo.pause();
  playerVideo.removeAttribute("src");
  playerVideo.load();
}

function wirePreviewVideos(root: HTMLElement, hitsById: Map<string, Hit>): void {
  root.querySelectorAll<HTMLVideoElement>("video").forEach((video) => {
    // The resting frame (the thumbnail) is the middle of the chunk, which shows more than its first frame.
    const rest = (): void => {
      if (Number.isFinite(video.duration) && video.duration > 0) video.currentTime = video.duration / 2;
    };
    video.addEventListener("loadedmetadata", rest);
    if (video.readyState >= 1) rest();
    video.addEventListener("mouseenter", () => {
      video.currentTime = 0; // the preview plays the whole chunk
      void video.play();
    });
    video.addEventListener("mouseleave", () => {
      video.pause();
      rest();
    });
    video.addEventListener("click", () => {
      video.pause();
      rest();
      const id = video.dataset.chunk;
      const hit = id ? hitsById.get(id) : undefined;
      if (hit) openPlayer(hit);
    });
  });
}

function setEmptyMessage(title: string, hint?: string): void {
  empty.style.display = "block";
  grid.innerHTML = "";
  gridHeader.hidden = true;
  const titleEl = empty.firstElementChild;
  if (titleEl) titleEl.textContent = title;
  const hintEl = empty.querySelector(".hint");
  if (hintEl && hint) hintEl.textContent = hint;
}

function cardHtml(h: Hit, i: number): string {
  return `
    <div class="clip">
      <div class="rank ${i === 0 && mode === "search" ? "top" : ""}">${mode === "search" ? `#${i + 1}` : uploadedBadge(h.uploaded_at)}</div>
      <video src="/api/clip/${encodeURIComponent(h.chunk_id)}" data-chunk="${h.chunk_id}" muted loop playsinline preload="metadata" title="Click to enlarge"></video>
      <div class="meta">
        <span>
          <span class="id" title="${h.clip_id}">${h.clip_id}</span><br>
          <span class="timecode"><b>${tc(h.start_sec)}–${tc(h.end_sec)}</b> in source · ${h.duration.toFixed(1)}s</span>
        </span>
        <span>
          <button class="similar" type="button" data-similar="${h.chunk_id}">≈ More</button>
          <button class="reveal" type="button" data-reveal="${h.chunk_id}">Reveal ↗</button>
        </span>
      </div>
      ${
        h.more_matches && lastQid
          ? `<button class="expand-bar" type="button" data-expand-clip="${h.clip_id}" data-expand-chunk="${h.chunk_id}">${h.more_matches} more matching scene${h.more_matches === 1 ? "" : "s"} in this clip ▾</button>
      <div class="scenes" hidden></div>`
          : ""
      }
    </div>`;
}

// Attach the behaviour of the cards under ``root`` (a fragment or the grid itself).
function wireCards(root: HTMLElement, hits: Hit[]): void {
  wirePreviewVideos(root, new Map(hits.map((h) => [h.chunk_id, h])));
  root.querySelectorAll<HTMLButtonElement>("[data-expand-clip]").forEach((btn) => {
    btn.addEventListener("click", () => void toggleScenes(btn));
  });
  root.querySelectorAll<HTMLButtonElement>("[data-similar]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.similar;
      if (id) void similar(id);
    });
  });
  root.querySelectorAll<HTMLButtonElement>("[data-reveal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.reveal;
      if (id) void reveal(id, btn);
    });
  });
}

function updateShowMore(): void {
  const left = pendingHits.length - shownCount;
  showMore.hidden = left <= 0 && !moreAvailable;
  showMore.disabled = false;
  showMore.textContent = left > 0 ? `Next results · ${left} ready` : "Next results";
}

function appendCards(page: Hit[]): void {
  const frag = document.createElement("div");
  frag.innerHTML = page.map((h, i) => cardHtml(h, shownCount + i)).join("");
  wireCards(frag, page);
  grid.append(...frag.children);
  shownCount += page.length;
}

showMore.addEventListener("click", async () => {
  if (pendingHits.length - shownCount <= 0 && moreAvailable && lastQid) {
    // Everything fetched is on screen: ask Elasticsearch for the clips after those.
    showMore.disabled = true;
    showMore.textContent = "Searching…";
    try {
      const data = await searchMore(lastQid, [...new Set(pendingHits.map((h) => h.clip_id))], moreExcludeChunk);
      setDebug(data.debug);
      pendingHits = [...pendingHits, ...data.hits];
      moreAvailable = !!data.has_more && data.hits.length > 0;
    } catch (e) {
      showMore.disabled = false;
      showMore.textContent = "Next results";
      alert(`Could not load more: ${(e as Error).message}`);
      return;
    }
  }
  appendCards(pendingHits.slice(shownCount, shownCount + PAGE));
  updateShowMore();
});

function render(hits: Hit[], emptyMessage = "No matches. Try different words.", more = false): void {
  hideCompare();
  pendingHits = hits;
  moreAvailable = more;
  shownCount = Math.min(PAGE, hits.length);
  if (!hits.length) {
    setEmptyMessage(emptyMessage, mode === "recent" ? EMPTY_DEFAULT_HINT : undefined);
    updateShowMore();
    return;
  }
  empty.style.display = "none";
  gridHeader.hidden = mode !== "recent";
  grid.innerHTML = hits.slice(0, shownCount).map(cardHtml).join("");
  wireCards(grid, hits.slice(0, shownCount));
  updateShowMore();
}

async function loadRecent(): Promise<void> {
  try {
    const data = await fetchRecent(9);
    mode = "recent";
    lastQid = null;
    latEl.textContent = "";
    render(data.hits, EMPTY_DEFAULT);
  } catch {
    // backend not ready yet; poll will retry on the next chunk-count change
  }
}

function formatBytes(n: number | null): string {
  if (n === null) return "–";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

function indexCard(id: string): HTMLButtonElement {
  let card = indexesEl.querySelector<HTMLButtonElement>(`[data-index="${id}"]`);
  if (!card) {
    card = document.createElement("button");
    card.type = "button";
    card.className = "index-card";
    card.dataset.index = id;
    card.setAttribute("role", "radio");
    card.innerHTML = `
      <div class="index-head"><strong></strong><span class="index-state"></span></div>
      <div class="index-desc"></div>
      <div class="progress-track"><div class="progress-fill"></div></div>
      <dl class="index-meta">
        <dt>chunks</dt><dd class="m-chunks"></dd>
        <dt>build time</dt><dd class="m-build"></dd>
        <dt>size</dt><dd class="m-size"></dd>
      </dl>
      <div class="index-lat"></div>`;
    card.addEventListener("click", () => selectIndex(id));
    indexesEl.appendChild(card);
  }
  return card;
}

// Cards are created once and updated in place so the bars animate smoothly.
function renderIndexes(indexes: IndexStatus[], expected = lastExpected): void {
  lastIndexes = indexes;
  lastExpected = expected;
  const selected = getSelectedIndex();
  for (const ix of indexes) {
    const card = indexCard(ix.id);
    // Against the whole library, not just what is recorded so far: the bar must not read 100% at half way.
    const total = Math.max(ix.chunks_total, expected);
    const estimated = total > ix.chunks_total;
    const pct = total > 0 ? Math.min((ix.chunks_done / total) * 100, 100) : 0;
    const busy = ix.state === "indexing";
    const done = ix.state === "ready" && ix.chunks_done >= total;
    card.classList.toggle("selected", ix.id === selected);
    card.classList.toggle("done", done);
    card.setAttribute("aria-checked", String(ix.id === selected));
    card.querySelector("strong")!.textContent = `${ix.label} (${ix.storage})`;
    const state = card.querySelector<HTMLElement>(".index-state")!;
    state.textContent = busy ? `indexing ${ix.current ?? ""}` : ix.state;
    state.classList.toggle("busy", busy);
    card.querySelector(".index-desc")!.textContent = ix.description;
    card.querySelector<HTMLElement>(".progress-fill")!.style.width = `${pct.toFixed(1)}%`;
    card.querySelector(".m-chunks")!.textContent = `${ix.chunks_done} / ${estimated ? "≈" : ""}${total}`;
    card.querySelector(".m-build")!.textContent = `${ix.build_s.toFixed(1)}s`;
    card.querySelector(".m-size")!.textContent = formatBytes(ix.size_bytes);
    const ms = lastSearchMs[ix.id];
    card.querySelector(".index-lat")!.textContent =
      ms === undefined ? "" : `last search ${ms.toFixed(1)}ms`;
  }
}

// Replay the current search after the index or the per-clip pick changed.
function replay(): void {
  if (!compareEl.hidden) void runCompare();
  else if (mode === "search") {
    if (imageB64) void findByImage();
    else void dispatchFromLocation();
  }
}

function selectIndex(id: string): void {
  if (id === getSelectedIndex()) return;
  setSelectedIndex(id);
  renderIndexes(lastIndexes);
  if (compareEl.hidden) replay();
}

function renderPick(): void {
  document.querySelectorAll<HTMLButtonElement>(".pick").forEach((b) => {
    const on = b.dataset.pick === getPick();
    b.classList.toggle("active", on);
    b.setAttribute("aria-checked", String(on));
  });
}

document.querySelectorAll<HTMLButtonElement>(".pick").forEach((b) => {
  b.addEventListener("click", () => {
    const p = b.dataset.pick as SceneMode;
    if (p === getPick()) return;
    setPick(p);
    renderPick();
    replay();
  });
});
renderPick();

function hideCompare(): void {
  compareEl.hidden = true;
  grid.hidden = false;
}

// ---------------------------------------------------------------- compare

function renderCompare(data: CompareResponse, label: string): void {
  const baseline = new Set(data.indexes.find((i) => i.id === "flat")?.chunk_ids ?? []);
  const hitsById = new Map<string, Hit>();
  compareEl.innerHTML = `
    <div class="compare-head">
      <span>${label} · same query on every index · median of ${data.runs} runs after warm-up · embed ${data.embed_ms.toFixed(0)}ms</span>
      <button type="button" class="folder" id="compare-close">Back to results</button>
    </div>
    <div class="compare-cols">
      ${data.indexes
        .map((ix) => {
          data.indexes.forEach((i) => i.hits.forEach((h) => hitsById.set(h.chunk_id, h)));
          const recall = ix.recall === null ? "–" : `${Math.round(ix.recall * 100)}%`;
          if (ix.error || ix.search_ms === null) {
            return `
        <div class="compare-col">
          <div class="compare-title">${ix.label}</div>
          <div class="compare-stat">unavailable: ${(ix.error ?? "").replace(/</g, "&lt;")}</div>
        </div>`;
          }
          return `
        <div class="compare-col">
          <div class="compare-title">${ix.label}</div>
          <div class="compare-stat"><b>${ix.search_ms.toFixed(1)}ms</b> search</div>
          <div class="compare-stat"><b>${recall}</b> recall@${data.k} vs brute force</div>
          ${ix.hits
            .slice(0, 4)
            .map(
              (h) => `
            <div class="compare-hit ${baseline.has(h.chunk_id) ? "" : "miss"}" title="${baseline.has(h.chunk_id) ? "" : "not in the exact top results"}">
              <video src="/api/clip/${encodeURIComponent(h.chunk_id)}" data-chunk="${h.chunk_id}" muted loop playsinline preload="metadata"></video>
              <span class="timecode">${h.clip_id} · <b>${tc(h.start_sec)}</b></span>
            </div>`
            )
            .join("")}
        </div>`;
        })
        .join("")}
    </div>`;
  wirePreviewVideos(compareEl, hitsById);
  $("compare-close").addEventListener("click", hideCompare);
}

async function runCompare(): Promise<void> {
  const query = qInput.value.trim();
  if (!imageB64 && !query) return;
  compareBtn.disabled = true;
  compareBtn.textContent = "…";
  try {
    const data = await compareIndexes(imageB64 ? { image_b64: imageB64 } : { query });
    empty.style.display = "none";
    gridHeader.hidden = true;
    grid.hidden = true;
    compareEl.hidden = false;
    renderCompare(data, imageB64 ? "image query" : `“${query}”`);
    lastQid = null;
    latEl.textContent = "";
  } catch (e) {
    alert(`Compare failed: ${(e as Error).message}`);
  } finally {
    compareBtn.disabled = false;
    compareBtn.textContent = "Compare";
  }
}

compareBtn.addEventListener("click", () => void runCompare());

// ------------------------------------------------------------------ stats

const GB = 1024 ** 3;
let statsBasis: "measured" | "theory" = "measured";
let statsTimer: number | undefined;
let lastStats: StatsResponse | null = null;

function bytesLabel(n: number | null | undefined): string {
  if (n === null || n === undefined) return "–";
  const units = ["B", "KB", "MB", "GB", "TB", "PB"];
  let v = n;
  let u = 0;
  while (v >= 1024 && u < units.length - 1) {
    v /= 1024;
    u++;
  }
  return `${v >= 100 || u === 0 ? v.toFixed(0) : v.toFixed(1)} ${units[u]}`;
}

function durationLabel(s: number | null | undefined): string {
  if (s === null || s === undefined) return "–";
  if (s < 90) return `${s.toFixed(1)} s`;
  if (s < 5400) return `${(s / 60).toFixed(1)} min`;
  if (s < 172800) return `${(s / 3600).toFixed(1)} h`;
  return `${(s / 86400).toFixed(1)} days`;
}

function sizeLabel(n: number): string {
  return `${n / 1_000_000}M`;
}

function renderStats(d: StatsResponse): void {
  lastStats = d;
  const heap = d.heap
    ? `${bytesLabel(d.heap.used_bytes)} used of ${bytesLabel(d.heap.max_bytes)}`
    : "not available on this deployment";
  const ramMax = Math.max(...d.indexes.map((i) => i.ram_bytes ?? 0), 1);
  statsView.innerHTML = `
    <h2>What each index costs</h2>
    <p class="stats-note">
      Vectors are memory-mapped: they live in the OS page cache (<b>off-heap RAM</b>),
      not in the JVM heap. Current JVM heap: <b>${heap}</b>. The heap stays roughly
      flat as vectors grow, so what you size for is off-heap RAM. Numbers
      below are ${d.dims}-d float32 vectors.
    </p>
    <table class="stats-table">
      <thead><tr><th>Index</th><th>Vectors</th><th>Disk</th><th>Off-heap RAM needed</th><th></th><th>Build time</th><th>Per 1k vectors</th></tr></thead>
      <tbody>
      ${d.indexes
        .map((i) => {
          const pct = i.ram_bytes ? (i.ram_bytes / ramMax) * 100 : 0;
          const per1k = i.built_chunks ? durationLabel((i.build_s / i.built_chunks) * 1000) : "–";
          return `<tr>
            <td><b>${i.label}</b><br><span class="muted">${i.type}</span></td>
            <td>${i.docs ?? "–"}</td>
            <td>${bytesLabel(i.size_bytes)}</td>
            <td>${bytesLabel(i.ram_bytes)}${i.graph_estimated ? '<br><span class="muted">graph estimated</span>' : ""}</td>
            <td class="barcell"><div class="statbar"><div style="width:${pct.toFixed(1)}%"></div></div></td>
            <td>${durationLabel(i.build_s)}<br><span class="muted">${i.built_chunks} chunks sent</span></td>
            <td>${per1k}</td></tr>`;
        })
        .join("")}
      </tbody>
    </table>

    <h2>Projection</h2>
    <div class="basis">
      <button type="button" class="pick ${statsBasis === "measured" ? "active" : ""}" data-basis="measured">From this corpus</button>
      <button type="button" class="pick ${statsBasis === "theory" ? "active" : ""}" data-basis="theory">Elastic formulas</button>
    </div>
    <p class="stats-note">${
      statsBasis === "measured"
        ? "Per-vector cost observed above, scaled linearly. A small corpus overstates disk (fixed segment overhead) and understates build time (HNSW and DiskBBQ get slower as they grow, merges add cost)."
        : "Sizing formulas from the Elasticsearch kNN tuning guide (HNSW m=16, 1-bit BBQ, 384 vectors per DiskBBQ cluster). Disk includes the float32 vectors kept for rescoring; build time can't be derived from a formula."
    }</p>
    <table class="stats-table">
      <thead><tr><th rowspan="2">Index</th>${d.sizes
        .map((n) => `<th colspan="${statsBasis === "measured" ? 3 : 2}" class="grp">${sizeLabel(n)} vectors</th>`)
        .join("")}</tr>
      <tr>${d.sizes
        .map(
          () =>
            `<th>Disk</th><th>Off-heap RAM</th>${statsBasis === "measured" ? "<th>Build</th>" : ""}`
        )
        .join("")}</tr></thead>
      <tbody>
      ${d.indexes
        .map(
          (i) => `<tr><td><b>${i.label}</b></td>${d.sizes
            .map((n) => {
              const key = String(n);
              if (statsBasis === "theory") {
                const t = i.theory[key];
                return `<td>${bytesLabel(t.disk)}</td><td>${bytesLabel(t.ram)}</td>`;
              }
              const m = i.measured[key];
              return `<td>${bytesLabel(m.disk)}</td><td>${bytesLabel(m.ram)}</td><td>${durationLabel(m.build_s)}</td>`;
            })
            .join("")}</tr>`
        )
        .join("")}
      </tbody>
    </table>
    <p class="stats-note">
      Reading it: brute force and HNSW need the full float32 vectors in RAM
      (${bytesLabel(theoryRam(d, "flat", 100_000_000))} for 100M), BBQ keeps only 1-bit codes and the graph there,
      and DiskBBQ pages clusters in from disk on demand, so it can run on a
      fraction of its listed RAM (about ${(theoryRam(d, "flat", 100_000_000) / GB).toFixed(0)} GB → a few tens of GB).
    </p>`;
  statsView.querySelectorAll<HTMLButtonElement>("[data-basis]").forEach((b) => {
    b.addEventListener("click", () => {
      statsBasis = b.dataset.basis as "measured" | "theory";
      if (lastStats) renderStats(lastStats);
    });
  });
}

function theoryRam(d: StatsResponse, id: string, n: number): number {
  return d.indexes.find((i) => i.id === id)?.theory[String(n)].ram ?? 0;
}

async function refreshStats(): Promise<void> {
  try {
    renderStats(await fetchStats());
  } catch (e) {
    statsView.innerHTML = `<p class="stats-note">Stats unavailable: ${(e as Error).message}</p>`;
  }
}

type View = "search" | "stats" | "debug";
let currentView: View = "search";

function setDebug(info: DebugInfo | undefined): void {
  lastDebug = info ?? null;
  if (currentView === "debug") renderDebug(debugView, lastDebug);
}

function showView(view: View): void {
  currentView = view;
  searchView.hidden = view !== "search";
  statsView.hidden = view !== "stats";
  debugView.hidden = view !== "debug";
  if (view === "debug") renderDebug(debugView, lastDebug);
  document.querySelectorAll<HTMLButtonElement>(".navbtn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === view);
  });
  window.clearInterval(statsTimer);
  if (view === "stats") {
    void refreshStats();
    statsTimer = window.setInterval(() => void refreshStats(), 5000);
  }
}

document.querySelectorAll<HTMLButtonElement>(".navbtn").forEach((b) => {
  b.addEventListener("click", () => showView(b.dataset.view as View));
});

function recordLatency(searchMs: number): void {
  lastSearchMs[getSelectedIndex()] = searchMs;
  renderIndexes(lastIndexes);
}

async function poll(): Promise<void> {
  try {
    const s = await fetchStatus();
    libPath.textContent = shortenPath(s.watch_dir);
    libPath.title = s.watch_dir;
    $("s-clips").textContent = s.library_total > s.clips ? `${s.clips} / ${s.library_total}` : String(s.clips);
    $("s-chunks").textContent = String(s.chunks);
    $("s-state").innerHTML =
      s.state === "processing"
        ? `<span class="busy">⚙ embedding ${s.current ?? ""} · ${Math.min(s.queue_done + 1, s.queue_total)} of ${s.queue_total}</span>`
        : s.state === "switching"
          ? `<span class="busy">switching library…</span>`
          : `<span>● ${s.state}</span>`;
    renderIndexes(s.indexes, s.chunks_expected);
    eventsEl.innerHTML = (s.events || [])
      .map((e) => `<div>${e.t} · ${e.msg}</div>`)
      .join("");

    // Refresh the landing grid when new footage finishes indexing.
    if (mode === "recent" && s.chunks !== lastChunks) {
      lastChunks = s.chunks;
      void loadRecent();
    }
  } catch {
    $("s-state").textContent = "backend offline";
  }
}

async function changeFolder(): Promise<void> {
  changeFolderBtn.disabled = true;
  changeFolderBtn.textContent = "Picking…";
  try {
    const res = await pickAndSetLibrary();
    libPath.textContent = shortenPath(res.watch_dir);
    libPath.title = res.watch_dir;
    mode = "recent";
    lastChunks = -1;
    setEmptyMessage(
      "Indexing your library…",
      "Videos in this folder will appear here as they finish embedding."
    );
    await poll();
  } catch (e) {
    const msg = (e as Error).message;
    if (!/no folder selected/i.test(msg)) {
      alert(`Could not change library: ${msg}`);
    }
  } finally {
    changeFolderBtn.disabled = false;
    changeFolderBtn.textContent = "Change folder…";
  }
}

async function goHome(push = true): Promise<void> {
  cancelLive();
  clearImage();
  qInput.value = "";
  if (push) pushUrl(location.pathname);
  await loadRecent();
}

// Search as you type: a search starts once the field has not changed for LIVE_DELAY ms.
const LIVE_DELAY = 300;
const LIVE_MIN_CHARS = 2;
let liveTimer = 0;
let lastQuery = "";
let searchSeq = 0; // only the latest search may draw: an older answer arriving late is dropped

function cancelLive(): void {
  window.clearTimeout(liveTimer);
  searchSeq++;
  lastQuery = ""; // typing the same words again after another kind of search must search again
}

async function runTextSearch(query: string, push = true, live = false): Promise<void> {
  const seq = ++searchSeq;
  lastQuery = query;
  if (!live) {
    goBtn.disabled = true;
    goBtn.textContent = "…";
  }
  try {
    const data = await searchText(query);
    if (seq !== searchSeq) return;
    moreExcludeChunk = null;
    setDebug(data.debug);
    mode = "search";
    lastQid = data.qid ?? null;
    latEl.innerHTML = `<span class="lat">embed ${data.embed_ms.toFixed(0)}ms · search ${data.search_ms.toFixed(1)}ms</span>`;
    recordLatency(data.search_ms);
    render(data.hits, undefined, !!data.has_more);
    const url = `${location.pathname}?q=${encodeURIComponent(query)}`;
    if (live) history.replaceState(null, "", url); // keystrokes must not fill the back button
    else if (push) pushUrl(url);
  } catch (e) {
    if (seq === searchSeq) setEmptyMessage(`Search failed: ${(e as Error).message}`);
  } finally {
    goBtn.disabled = false;
    goBtn.textContent = "Find";
  }
}

async function find(): Promise<void> {
  if (imageB64) {
    await findByImage();
    return;
  }
  const query = qInput.value.trim();
  if (!query) {
    await goHome();
    return;
  }
  await runTextSearch(query);
}

async function findByImage(): Promise<void> {
  if (!imageB64) return;
  cancelLive();
  goBtn.disabled = true;
  goBtn.textContent = "…";
  try {
    const data = await searchImage(imageB64);
    moreExcludeChunk = null;
    setDebug(data.debug);
    mode = "search";
    lastQid = data.qid ?? null;
    latEl.innerHTML = `<span class="lat">image query · embed ${data.embed_ms.toFixed(0)}ms · search ${data.search_ms.toFixed(1)}ms</span>`;
    recordLatency(data.search_ms);
    render(data.hits, undefined, !!data.has_more);
    // Image queries can't be encoded in the URL; just clear stale params.
    history.replaceState(null, "", location.pathname);
  } catch (e) {
    alert(`Image search failed: ${(e as Error).message}`);
  } finally {
    goBtn.disabled = false;
    goBtn.textContent = "Find";
  }
}

function clearImage(): void {
  imageB64 = null;
  imageFileInput.value = "";
  queryChip.classList.remove("visible", "by-video");
  qVideo.pause();
  qVideo.removeAttribute("src");
  qVideo.load();
}

function loadImageFile(file: File): void {
  if (!file.type.startsWith("image/")) {
    alert("Please choose an image file (JPEG, PNG, WebP, …).");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    const dataUrl = String(reader.result);
    imageB64 = dataUrl.split(",")[1] ?? null;
    qImg.src = dataUrl;
    qLabel.textContent = "searching by image";
    queryChip.classList.add("visible");
    qInput.value = "";
    void findByImage();
  };
  reader.readAsDataURL(file);
}

// The chunk a "More like this" search started from is shown where a reference image would be.
function showQueryChunk(chunkId: string): void {
  qLabel.textContent = "more like this scene";
  qVideo.src = `/api/clip/${encodeURIComponent(chunkId)}`;
  queryChip.classList.add("visible", "by-video");
}

async function similar(chunkId: string, push = true): Promise<void> {
  cancelLive();
  clearImage();
  qInput.value = "";
  showQueryChunk(chunkId);
  try {
    const data = await searchSimilar(chunkId);
    moreExcludeChunk = chunkId; // the starting scene is never one of its own results
    setDebug(data.debug);
    mode = "search";
    lastQid = data.qid ?? null;
    latEl.innerHTML = `<span class="lat">similar via stored vector · search ${data.search_ms.toFixed(1)}ms · no embedding call</span>`;
    recordLatency(data.search_ms);
    render(data.hits, undefined, !!data.has_more);
    if (push) pushUrl(`${location.pathname}?similar=${encodeURIComponent(chunkId)}`);
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (e) {
    clearImage();
    alert(`Similar search failed: ${(e as Error).message}`);
  }
}

// Restore the view described by the current URL (initial load + back/forward).
async function dispatchFromLocation(): Promise<void> {
  const params = new URLSearchParams(location.search);
  const q = params.get("q");
  const sim = params.get("similar");
  if (q) {
    qInput.value = q;
    await runTextSearch(q, false);
  } else if (sim) {
    await similar(sim, false);
  } else {
    await goHome(false);
  }
}

async function toggleScenes(btn: HTMLButtonElement): Promise<void> {
  const scenes = btn.nextElementSibling as HTMLElement | null;
  if (!scenes) return;
  if (!scenes.hidden) {
    scenes.hidden = true;
    btn.textContent = btn.textContent!.replace("▴", "▾");
    return;
  }
  if (!scenes.dataset.loaded) {
    if (!lastQid) return;
    btn.disabled = true;
    try {
      const data = await fetchClipMatches(
        lastQid,
        btn.dataset.expandClip!,
        btn.dataset.expandChunk
      );
      scenes.innerHTML = data.hits.length
        ? data.hits
            .map(
              (s) => `
        <div class="scene">
          <video src="/api/clip/${encodeURIComponent(s.chunk_id)}" data-chunk="${s.chunk_id}" muted loop playsinline preload="metadata" title="Click to enlarge"></video>
          <span class="timecode"><b>${tc(s.start_sec)}–${tc(s.end_sec)}</b> · ${s.duration.toFixed(1)}s</span>
        </div>`
            )
            .join("")
        : `<div class="scene-empty">No other matching scenes.</div>`;
      wirePreviewVideos(scenes, new Map(data.hits.map((s) => [s.chunk_id, s])));
      scenes.dataset.loaded = "1";
    } catch (e) {
      alert(`Could not expand: ${(e as Error).message}`);
      return;
    } finally {
      btn.disabled = false;
    }
  }
  scenes.hidden = false;
  btn.textContent = btn.textContent!.replace("▾", "▴");
}

// Files downloaded from YouTube are named after the video id (11 characters).
const YOUTUBE_NAME = /^[A-Za-z0-9_-]{11}$/;

async function reveal(chunkId: string, btn: HTMLButtonElement): Promise<void> {
  // A tab opened later, after the lookup, would be blocked as a popup: open it now, fill it in afterwards.
  const clip = chunkId.replace(/__\d+__\d+$/, "");
  const tab = YOUTUBE_NAME.test(clip) ? window.open("about:blank", "_blank") : null;
  try {
    const url = tab ? await fetchSourceLink(chunkId) : null;
    if (tab && url) {
      tab.opener = null;
      tab.location.href = url;
      btn.textContent = "Opened on YouTube ✓";
      btn.classList.add("done");
      return;
    }
    tab?.close(); // not on YouTube (anymore): show the file in its folder instead
    const ok = await revealClip(chunkId);
    if (ok) {
      btn.textContent = "Revealed ✓";
      btn.classList.add("done");
    } else {
      btn.textContent = "not found";
    }
  } catch {
    tab?.close();
    btn.textContent = "error";
  }
}

["dragenter", "dragover"].forEach((ev) => {
  searchRow.addEventListener(ev, (e) => {
    e.preventDefault();
    searchRow.classList.add("dropping");
  });
});
["dragleave", "drop"].forEach((ev) => {
  searchRow.addEventListener(ev, (e) => {
    e.preventDefault();
    searchRow.classList.remove("dropping");
  });
});

searchRow.addEventListener("drop", (e) => {
  const dt = (e as DragEvent).dataTransfer;
  if (!dt) return;
  const file = [...dt.files].find((f) => f.type.startsWith("image/"));
  if (file) loadImageFile(file);
});

uploadImageBtn.addEventListener("click", () => imageFileInput.click());
imageFileInput.addEventListener("change", () => {
  const file = imageFileInput.files?.[0];
  if (file) loadImageFile(file);
});

let pipelineTimer = 0;

async function refreshPipeline(): Promise<void> {
  try {
    renderPipeline(pipelineEl, await fetchProgress());
  } catch {
    pipelineEl.textContent = "backend offline";
  }
}

// Polled every second, only while the panel is open.
pipelineToggle.addEventListener("click", () => {
  const open = pipelineEl.hidden;
  pipelineEl.hidden = !open;
  pipelineToggle.classList.toggle("open", open);
  pipelineToggle.textContent = open ? "pipeline ▴" : "pipeline ▾";
  window.clearInterval(pipelineTimer);
  if (open) {
    void refreshPipeline();
    pipelineTimer = window.setInterval(() => void refreshPipeline(), 1000);
  }
});

logToggle.addEventListener("click", () => {
  logOpen = !logOpen;
  eventsEl.hidden = !logOpen;
  logToggle.classList.toggle("open", logOpen);
  logToggle.textContent = logOpen ? "log ▴" : "log ▾";
});

$("player-close").addEventListener("click", closePlayer);
playerModal.addEventListener("click", (e) => {
  if (e.target === playerModal) closePlayer();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !playerModal.hidden) closePlayer();
});

// Clearing the query (image or chunk) goes back to "match all": the latest additions.
$("clear-image").addEventListener("click", () => void goHome());
wirePreviewVideos(queryChip, new Map()); // the query chunk previews on hover like any other
$("logo").addEventListener("click", () => void goHome());
changeFolderBtn.addEventListener("click", () => void changeFolder());
goBtn.addEventListener("click", () => void find());
qInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    cancelLive();
    void find();
  }
});
qInput.addEventListener("input", () => {
  window.clearTimeout(liveTimer);
  const query = qInput.value.trim();
  if (query === lastQuery) return; // the value did not really change (spaces, undo): nothing to do
  if (query && query.length < LIVE_MIN_CHARS) return; // wait for something worth embedding
  liveTimer = window.setTimeout(() => {
    if (!query) {
      void goHome(); // an emptied field is "match all" again
      return;
    }
    clearImage(); // typing takes over from a reference image
    void runTextSearch(query, true, true);
  }, LIVE_DELAY);
});
window.addEventListener("popstate", () => void dispatchFromLocation());

void poll();
void dispatchFromLocation();
setInterval(() => void poll(), 3000);
