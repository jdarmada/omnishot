"""Live state of the clips being ingested, served by ``GET /api/progress``.

Clips move through the pipeline together: one is embedding while the next is being
chunked. The snapshot describes the one embedding (else the oldest one) and lists the
others under ``next``. Each scene is a string with one character per chunk:

    ``.`` waiting   ``~`` embedding   ``#`` embedded   ``c`` cached   ``x`` failed (retry pending)
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

PENDING, EMBEDDING, DONE, CACHED, FAILED = ".", "~", "#", "c", "x"
_DONE_STATES = (DONE, CACHED)


@dataclass
class _Run:
    phase: str = "chunking"
    video_len: str | None = None
    started: float = field(default_factory=time.time)
    scenes: list[list[str]] = field(default_factory=list)
    where: dict[str, tuple[int, int]] = field(default_factory=dict)  # chunk_id → (scene, position)


class IngestProgress:
    """Thread-safe progress of the clips currently chunked and embedded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, _Run] = {}  # insertion order = pipeline order

    def begin(self, clip: str) -> None:
        """A clip was picked up: scene detection and chunk extraction are running."""
        with self._lock:
            self._runs[clip] = _Run()

    def start(self, clip: str, video_len: str, scenes: Iterable[Iterable[str]], cached: set[str]) -> None:
        """Chunking is done: ``scenes`` lists the chunk ids of every scene, in order."""
        with self._lock:
            run = self._runs.setdefault(clip, _Run())
            run.phase, run.video_len = "embedding", video_len
            run.scenes, run.where = [], {}
            for s, ids in enumerate(scenes):
                row = []
                for k, cid in enumerate(ids):
                    run.where[cid] = (s, k)
                    row.append(CACHED if cid in cached else PENDING)
                run.scenes.append(row)

    def mark(self, clip: str, chunk_id: str, state: str) -> None:
        with self._lock:
            run = self._runs.get(clip)
            pos = run.where.get(chunk_id) if run else None
            if pos:
                run.scenes[pos[0]][pos[1]] = state

    def finish(self, clip: str) -> None:
        with self._lock:
            self._runs.pop(clip, None)

    def snapshot(self) -> dict:
        with self._lock:
            if not self._runs:
                return {"phase": "idle", "clip": None, "video_len": None, "elapsed": 0.0,
                        "total": 0, "done": 0, "scenes": [], "next": []}
            names = list(self._runs)
            active = next((n for n in names if self._runs[n].phase == "embedding"), names[0])
            run = self._runs[active]
            scenes = ["".join(row) for row in run.scenes]
            return {
                "phase": run.phase,
                "clip": active,
                "video_len": run.video_len,
                "elapsed": round(time.time() - run.started, 1),
                "total": sum(len(row) for row in run.scenes),
                "done": sum(row.count(st) for row in run.scenes for st in _DONE_STATES),
                "scenes": scenes,
                "next": [{"clip": n, "phase": self._runs[n].phase} for n in names if n != active],
            }
