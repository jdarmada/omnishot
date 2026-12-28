export interface Hit {
  chunk_id: string;
  clip_id: string;
  score: number;
  duration: number;
  start_sec: number;
  end_sec: number;
  uploaded_at?: string | null;
  more_matches?: number;
}

/** What the Debug tab shows about a search: the Elasticsearch request and response, vector abbreviated. */
export interface DebugInfo {
  index: string;
  query: Record<string, unknown>;
  search_ms: number;
  chunks_found: number;
  clips_shown: number;
  elasticsearch: { request: unknown; response: unknown };
}

export interface SearchResponse {
  hits: Hit[];
  embed_ms: number;
  search_ms: number;
  qid?: string;
  /** More clips may exist beyond the ones returned (the search was cut at its depth). */
  has_more?: boolean;
  debug?: DebugInfo;
}

export interface IndexStatus {
  id: string;
  label: string;
  storage: string;
  description: string;
  index: string;
  state: string;
  current: string | null;
  clips_done: number;
  clips_total: number;
  chunks_done: number;
  chunks_total: number;
  build_s: number;
  docs: number | null;
  size_bytes: number | null;
}

const INDEX_KEY = "omnishot.index";
export const DEFAULT_INDEX = "hnsw";

let selectedIndex = localStorage.getItem(INDEX_KEY) ?? DEFAULT_INDEX;

export function getSelectedIndex(): string {
  return selectedIndex;
}

export function setSelectedIndex(id: string): void {
  selectedIndex = id;
  localStorage.setItem(INDEX_KEY, id);
}

export type SceneMode = "best" | "start";
const PICK_KEY = "omnishot.pick";
let selectedPick: SceneMode = localStorage.getItem(PICK_KEY) === "start" ? "start" : "best";

export function getPick(): SceneMode {
  return selectedPick;
}

export function setPick(p: SceneMode): void {
  selectedPick = p;
  localStorage.setItem(PICK_KEY, p);
}

export interface CompareIndex {
  id: string;
  label: string;
  search_ms: number | null;
  error?: string;
  recall: number | null;
  chunk_ids: string[];
  hits: Hit[];
}

export interface CompareResponse {
  embed_ms: number;
  k: number;
  runs: number;
  indexes: CompareIndex[];
}

export interface Projection {
  disk: number | null;
  ram: number | null;
  build_s: number | null;
}

export interface IndexSizing {
  id: string;
  label: string;
  type: string;
  docs: number | null;
  size_bytes: number | null;
  off_heap: Record<string, number> | null;
  ram_bytes: number | null;
  graph_estimated: boolean;
  build_s: number;
  built_chunks: number;
  measured: Record<string, Projection>;
  theory: Record<string, { disk: number; ram: number }>;
}

export interface StatsResponse {
  dims: number;
  sizes: number[];
  heap: { used_bytes: number; max_bytes: number } | null;
  indexes: IndexSizing[];
}

export interface StatusResponse {
  indexes: IndexStatus[];
  /** Chunks the whole library should end up with (an estimate while videos are still unseen). */
  chunks_expected: number;
  clips: number;
  /** Videos in the library folder (embedded or not). */
  library_total: number;
  chunks: number;
  state: string;
  current: string | null;
  queue_done: number;
  queue_total: number;
  watch_dir: string;
  events: { t: string; msg: string }[];
}

export interface LibraryResponse {
  watch_dir: string;
  cleared?: boolean;
  path?: string;
}

async function parseError(r: Response): Promise<string> {
  try {
    const body = await r.json();
    return body.detail || r.statusText;
  } catch {
    return r.statusText;
  }
}

export async function fetchStatus(): Promise<StatusResponse> {
  const r = await fetch("/api/status");
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function fetchRecent(k = 9): Promise<SearchResponse> {
  const r = await fetch(`/api/recent?k=${k}`);
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function pickAndSetLibrary(): Promise<LibraryResponse> {
  const r = await fetch("/api/library/pick", { method: "POST" });
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function setLibrary(path: string): Promise<LibraryResponse> {
  const r = await fetch("/api/library", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function searchText(query: string, k = 30): Promise<SearchResponse> {
  const r = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, k, index: selectedIndex, pick: selectedPick }),
  });
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function searchImage(image_b64: string, k = 30): Promise<SearchResponse> {
  const r = await fetch("/api/search_image", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_b64, k, index: selectedIndex, pick: selectedPick }),
  });
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function searchSimilar(chunkId: string): Promise<SearchResponse> {
  const r = await fetch(`/api/similar/${encodeURIComponent(chunkId)}?index=${selectedIndex}&pick=${selectedPick}`, {
    method: "POST",
  });
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function fetchClipMatches(
  qid: string,
  clipId: string,
  excludeChunk?: string,
  k = 12
): Promise<{ hits: Hit[]; search_ms: number }> {
  const r = await fetch("/api/clip_matches", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      qid,
      clip_id: clipId,
      exclude_chunk: excludeChunk,
      k,
      index: selectedIndex,
    }),
  });
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function compareIndexes(
  input: { query: string } | { image_b64: string },
  k = 10
): Promise<CompareResponse> {
  const r = await fetch("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...input, k, pick: selectedPick }),
  });
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function fetchStats(): Promise<StatsResponse> {
  const r = await fetch("/api/stats");
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}

export async function revealClip(chunkId: string): Promise<boolean> {
  const r = await fetch(`/api/reveal/${encodeURIComponent(chunkId)}`, {
    method: "POST",
  });
  return r.ok;
}

/** Online home of the chunk's source (YouTube at the right second), or null when it is only local. */
export async function fetchSourceLink(chunkId: string): Promise<string | null> {
  const r = await fetch(`/api/source_link/${encodeURIComponent(chunkId)}`);
  if (!r.ok) return null;
  return (await r.json()).url ?? null;
}

/** The next clips of a search: same query, leaving out the clips already fetched. */
export async function searchMore(
  qid: string,
  clipIds: string[],
  excludeChunk: string | null,
): Promise<SearchResponse> {
  const r = await fetch("/api/search_more", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      qid,
      clip_ids: clipIds,
      exclude_chunk: excludeChunk,
      index: selectedIndex,
      pick: selectedPick,
    }),
  });
  if (!r.ok) throw new Error(await parseError(r));
  return r.json();
}
