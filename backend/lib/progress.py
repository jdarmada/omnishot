"""Live state of the clip being ingested, served by ``GET /api/progress``.

The watcher thread writes it, API requests and the terminal monitor read it.
Each scene is a string with one character per chunk:

    ``.`` waiting   ``~`` embedding   ``#`` embedded   ``c`` cached   ``x`` failed (retry pending)
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable

PENDING, EMBEDDING, DONE, CACHED, FAILED = ".", "~", "#", "c", "x"
_DONE_STATES = (DONE, CACHED)


class IngestProgress:
    """Thread-safe progress of the clip currently chunked and embedded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reset()

    def _reset(self) -> None:
        self._phase = "idle"
        self._clip: str | None = None
        self._video_len: str | None = None
        self._started = 0.0
        self._scenes: list[list[str]] = []
        self._where: dict[str, tuple[int, int]] = {}  # chunk_id → (scene, position)

    def begin(self, clip: str) -> None:
        """A clip was picked up: scene detection and chunk extraction are running."""
        with self._lock:
            self._reset()
            self._phase, self._clip, self._started = "chunking", clip, time.time()

    def start(self, video_len: str, scenes: Iterable[Iterable[str]], cached: set[str]) -> None:
        """Chunking is done: ``scenes`` lists the chunk ids of every scene, in order."""
        with self._lock:
            self._phase, self._video_len = "embedding", video_len
            self._scenes, self._where = [], {}
            for s, ids in enumerate(scenes):
                row = []
                for k, cid in enumerate(ids):
                    self._where[cid] = (s, k)
                    row.append(CACHED if cid in cached else PENDING)
                self._scenes.append(row)

    def mark(self, chunk_id: str, state: str) -> None:
        with self._lock:
            pos = self._where.get(chunk_id)
            if pos:
                self._scenes[pos[0]][pos[1]] = state

    def finish(self) -> None:
        with self._lock:
            self._reset()

    def snapshot(self) -> dict:
        with self._lock:
            scenes = ["".join(row) for row in self._scenes]
            total = sum(len(row) for row in self._scenes)
            done = sum(row.count(st) for row in self._scenes for st in _DONE_STATES)
            return {
                "phase": self._phase,
                "clip": self._clip,
                "video_len": self._video_len,
                "elapsed": round(time.time() - self._started, 1) if self._clip else 0.0,
                "total": total,
                "done": done,
                "scenes": scenes,
            }
