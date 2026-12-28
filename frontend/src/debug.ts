/** The Debug tab: the last search as Elasticsearch saw it, with formatted JSON. */

import type { DebugInfo } from "./api";

function esc(text: string): string {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

/** Pretty-printed JSON with a class per token type (keys, strings, numbers, literals). */
export function highlightJson(value: unknown): string {
  const text = JSON.stringify(value, null, 2) ?? "null";
  // Tokens are found in the raw text; every piece is escaped on its own afterwards.
  const token = /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g;
  let out = "";
  let last = 0;
  for (const m of text.matchAll(token)) {
    out += esc(text.slice(last, m.index));
    const [whole, str, colon, lit] = m;
    if (str) out += colon ? `<span class="j-key">${esc(str)}</span>${esc(colon)}` : `<span class="j-str">${esc(str)}</span>`;
    else out += `<span class="${lit ? "j-lit" : "j-num"}">${esc(whole)}</span>`;
    last = m.index + whole.length;
  }
  return out + esc(text.slice(last));
}

function block(title: string, note: string, value: unknown, open: boolean): string {
  return (
    `<details class="dbg-block"${open ? " open" : ""}><summary><strong>${esc(title)}</strong>` +
    `<span>${esc(note)}</span><button type="button" class="dbg-copy" data-copy="${esc(title)}">copy</button></summary>` +
    `<pre>${highlightJson(value)}</pre></details>`
  );
}

export function renderDebug(el: HTMLElement, d: DebugInfo | null): void {
  if (!d) {
    el.innerHTML = `<p class="stats-note">Run a search (text, image or “≈ More”) to see its Elasticsearch request and response here.</p>`;
    return;
  }
  const summary = [
    ["index", d.index],
    ["elasticsearch", `${d.search_ms} ms`],
    ["chunks found", String(d.chunks_found)],
    ["clips shown", `${d.clips_shown} (best chunk per clip)`],
  ]
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`)
    .join("");
  el.innerHTML =
    `<dl class="dbg-summary">${summary}</dl>` +
    block("query", "what was asked, and how it became a vector", d.query, true) +
    block("request", `POST /${d.index}/_search`, d.elasticsearch.request, true) +
    block("response", "first hits only; the vector is never returned", d.elasticsearch.response, false);
  el.querySelectorAll<HTMLButtonElement>(".dbg-copy").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault(); // inside <summary>: do not toggle the block
      const value = { query: d.query, request: d.elasticsearch.request, response: d.elasticsearch.response }[
        btn.dataset.copy as "query" | "request" | "response"
      ];
      void navigator.clipboard.writeText(JSON.stringify(value, null, 2)).then(() => {
        btn.textContent = "copied ✓";
        window.setTimeout(() => (btn.textContent = "copy"), 1200);
      });
    });
  });
}
