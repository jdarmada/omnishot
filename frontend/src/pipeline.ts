/** Live view of the ingestion pipeline: one line per thread, grouped by pool (GET /api/progress). */

export interface ThreadInfo {
  name: string;
  state: "busy" | "wait" | "idle" | "error";
  task: string;
  elapsed: number;
  last: string;
  last_ago: number | null;
}

export interface PoolInfo {
  id: string;
  label: string;
  unit: string;
  size: number;
  busy: number;
  queue: number;
  rate_per_min: number;
  threads: ThreadInfo[];
}

export interface ProgressResponse {
  phase: string;
  clip: string | null;
  video_len: string | null;
  elapsed: number;
  total: number;
  done: number;
  scenes: string[];
  next: { clip: string; phase: string }[];
  pools: PoolInfo[];
  library: { total: number; done: number };
}

export async function fetchProgress(): Promise<ProgressResponse> {
  const r = await fetch("/api/progress");
  if (!r.ok) throw new Error(r.statusText);
  return r.json();
}

// The glyph carries the meaning when colours are not distinguishable.
const GLYPH: Record<string, string> = { busy: "▶", wait: "⏸", idle: "💤", error: "❌" };
// Chunk states of the backend (lib/progress.py): pending, embedding, done, cached, failed.
const CHUNK_CLASS: Record<string, string> = { ".": "pending", "~": "embedding", "#": "done", c: "cached", x: "failed" };

function esc(text: string): string {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

function seconds(s: number): string {
  if (s < 10) return `${s.toFixed(1)}s`;
  if (s < 60) return `${Math.round(s)}s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m}m${String(Math.round(s % 60)).padStart(2, "0")}s` : `${Math.floor(m / 60)}h${String(m % 60).padStart(2, "0")}m`;
}

function bar(done: number, total: number): string {
  const pct = total ? Math.min(100, (done / total) * 100) : 0;
  return `<span class="pl-bar"><span style="width:${pct.toFixed(1)}%"></span></span>`;
}

function threadRow(t: ThreadInfo): string {
  const idle = t.state === "idle";
  const detail = idle ? (t.last ? `last: ${t.last} · ${seconds(t.last_ago ?? 0)} ago` : "idle") : t.task;
  const right = idle ? "" : seconds(t.elapsed);
  return (
    `<div class="pl-thread ${t.state}"><span class="pl-name">${esc(t.name)}</span>` +
    `<span class="pl-glyph" title="${t.state}">${GLYPH[t.state] ?? GLYPH.idle}</span>` +
    `<span class="pl-task" title="${esc(detail)}">${esc(detail)}</span><span class="pl-time">${right}</span></div>`
  );
}

function poolBlock(p: PoolInfo): string {
  const perSecond = p.unit === "chunks" || p.unit === "docs";
  const speed = perSecond ? `${(p.rate_per_min / 60).toFixed(1)} ${p.unit}/s` : `${p.rate_per_min.toFixed(1)} ${p.unit}/min`;
  const rate = p.rate_per_min ? ` · ${speed}` : "";
  return (
    `<div class="pl-pool"><div class="pl-pool-head"><strong>${esc(p.label)}</strong>` +
    `<span>${p.busy}/${p.size} busy · ${p.queue} ${esc(p.unit)} queued${rate}</span></div>` +
    p.threads.map(threadRow).join("") +
    `</div>`
  );
}

function clipBlock(s: ProgressResponse): string {
  if (!s.clip) return `<div class="pl-clip pl-none">No clip in progress</div>`;
  const map = s.scenes
    .map(
      (row) =>
        `<div class="pl-scene">${[...row].map((c) => `<i class="${CHUNK_CLASS[c] ?? "pending"}" title="${CHUNK_CLASS[c] ?? ""}"></i>`).join("")}</div>`,
    )
    .join("");
  const next = s.next.length ? `<div class="pl-next">next: ${s.next.map((n) => esc(n.clip)).join(", ")}</div>` : "";
  return (
    `<div class="pl-clip"><div class="pl-pool-head"><strong>${esc(s.clip)}${s.video_len ? ` [${esc(s.video_len)}]` : ""}</strong>` +
    `<span>${s.phase} · ${s.done}/${s.total} chunks · ${seconds(s.elapsed)}</span></div>` +
    `${bar(s.done, s.total)}<div class="pl-map">${map}</div>${next}</div>`
  );
}

export function renderPipeline(el: HTMLElement, s: ProgressResponse): void {
  el.innerHTML =
    `<div class="pl-pool-head"><strong>LIBRARY</strong><span>${s.library.done}/${s.library.total} videos</span></div>` +
    `${bar(s.library.done, s.library.total)}` +
    clipBlock(s) +
    s.pools.map(poolBlock).join("");
}
