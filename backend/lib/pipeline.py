"""Threaded ingestion pipeline: one chunker thread feeding a pool of embedding workers.

    submit() ─▶ [clip queue] ─▶ chunker (1 thread) ─▶ [chunk queue] ─▶ N embedding workers
                                                                              │
                              finish_fn(run), once every chunk of a clip is resolved ◀┘

* The chunker splits one clip at a time into scenes and chunks (``chunk_fn``).
* The workers embed one chunk each (``embed_fn``). A chunk that fails goes back to the
  end of the queue, up to ``attempts`` tries with a growing pause, then is left pending.
* When a clip has no chunk left to resolve, ``finish_fn`` records it. Indexing into
  Elasticsearch is not done here: ``finish_fn`` is expected to hand the clip over.
* The chunker holds at most ``1 + lookahead`` clips that are not finished, so it works on
  the next clip while the current one embeds but never extracts a whole library ahead.
* ``generation_fn`` returns the current library generation; work started under an older
  one (the library was switched meanwhile) is dropped instead of recorded.

Threading only: ``chunk_fn`` is CPU / subprocess bound and ``embed_fn`` waits on the
network, so the GIL is not the limit.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("omnishot")


def _short(error: Exception) -> str:
    """Cause of a failure in a few characters: ``429``, ``500``, ``timeout``…"""
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status:
        return str(status)
    return type(error).__name__.removesuffix("Error").lower() or "error"


@dataclass
class ClipRun:
    """One clip travelling through the pipeline."""

    name: str
    clip: Any
    chunks: list
    todo: list  # chunks still to embed (the others were already cached)
    data: dict = field(default_factory=dict)  # caller's own context
    generation: int = 0
    pending: list = field(default_factory=list)  # chunks given up on, for a later pass
    attempts: dict = field(default_factory=dict)
    remaining: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    holds_slot: bool = False
    queue: Any = None  # where this run's chunks wait (the pool's, or a private one when run inline)


class IngestPipeline:
    def __init__(
        self,
        *,
        chunk_fn: Callable[[str, Any, dict], ClipRun],
        embed_fn: Callable[[ClipRun, Any], None],
        finish_fn: Callable[[ClipRun], int],
        generation_fn: Callable[[], int] = lambda: 0,
        on_failure: Callable[[ClipRun, Any, Exception, int, bool, float], None] | None = None,
        on_abort: Callable[[str, Exception | None], None] | None = None,
        board: Any = None,
        describe: Callable[[ClipRun, Any], str] | None = None,
        workers: int = 3,
        lookahead: int = 1,
        attempts: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        self._chunk_fn, self._embed_fn, self._finish_fn = chunk_fn, embed_fn, finish_fn
        self._generation_fn = generation_fn
        self._on_failure, self._on_abort = on_failure, on_abort
        self._board = board  # optional ThreadBoard: what each thread is doing
        self._describe = describe or (lambda run, chunk: f"{run.name} · {chunk.chunk_id}")
        self.workers = max(1, workers)
        self.attempts = attempts
        self.retry_delay = retry_delay  # attribute: tests and callers may change it
        self._clips: queue.Queue = queue.Queue()
        self._tasks: queue.Queue = queue.Queue()
        self._slots = threading.Semaphore(1 + max(0, lookahead))
        self._inflight: set[str] = set()
        self._lock = threading.Lock()
        self._started = False

    # -- public -----------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        threading.Thread(target=self._chunker, name="chunker", daemon=True).start()
        for i in range(self.workers):
            threading.Thread(target=self._worker, name=f"embed-{i + 1}", daemon=True).start()

    def submit(self, name: str, clip: Any, extra: dict | None = None, generation: int | None = None) -> bool:
        """Queue a clip; False when it is already queued or running.

        ``generation`` is the library generation the caller scanned the clip under (default:
        the current one); if the library was switched since, the clip is dropped.
        """
        with self._lock:
            if name in self._inflight:
                return False
            self._inflight.add(name)
        self._clips.put((name, clip, extra or {}, self._generation_fn() if generation is None else generation))
        return True

    def queue_sizes(self) -> dict[str, int]:
        """Clips waiting for the chunker, chunks waiting for an embedding worker."""
        return {"clips": self._clips.qsize(), "chunks": self._tasks.qsize()}

    def in_flight(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._inflight)

    def run_sync(self, name: str, clip: Any, extra: dict | None = None) -> int:
        """Process one clip in the calling thread (no workers); returns its pending count."""
        with self._lock:
            self._inflight.add(name)
        try:
            inline: queue.Queue = queue.Queue()
            run = self._chunk(name, clip, extra or {}, self._generation_fn(), sink=inline)
            if run is None:
                return 0
            while run.remaining > 0:
                self._step(*inline.get_nowait())
            return run.data.get("pending_count", 0)
        finally:
            with self._lock:
                self._inflight.discard(name)

    # -- stages -----------------------------------------------------------

    def _chunk(
        self, name: str, clip: Any, extra: dict, generation: int, sink: queue.Queue | None = None
    ) -> ClipRun | None:
        try:
            if generation != self._generation_fn():
                self._drop(name)
                return None
            run = self._chunk_fn(name, clip, extra)
        except Exception as e:
            logger.error("%s: chunking failed: %s", name, e)
            self._drop(name, e)
            return None
        run.generation = generation
        run.holds_slot = sink is None
        run.queue = sink if sink is not None else self._tasks
        run.remaining = len(run.todo)
        if not run.todo:
            self._complete(run)
            return run
        for chunk in run.todo:
            run.queue.put((run, chunk))
        return run

    def _chunker(self) -> None:
        while True:
            name, clip, extra, generation = self._clips.get()
            self._board_do("wait", f"{name} · waiting for a free slot")
            self._slots.acquire()  # released by _complete / _release
            self._board_do("busy", f"{name} · starting")
            try:
                run = self._chunk(name, clip, extra, generation)
            except Exception:  # a bug here must not kill the thread nor leak the slot
                logger.exception("%s: unexpected chunker error", name)
                self._release(name, None)
                run = None
            if run is None:
                self._slots.release()
                self._board_do("idle", f"{name} · failed")
            else:
                self._board_do("tick")
                self._board_do("idle", f"{name} · {len(run.chunks)} chunks")

    def _board_do(self, method: str, *args: Any) -> None:
        """Tell the thread board what this thread is doing; it must never break the pipeline."""
        if self._board is None:
            return
        try:
            getattr(self._board, method)(*args)
        except Exception:
            logger.exception("thread board update failed")

    def _worker(self) -> None:
        while True:
            run, chunk = self._tasks.get()
            try:
                self._step(run, chunk)
            except Exception:
                logger.exception("%s: unexpected embedding worker error", run.name)
                self._resolve(run)  # count the chunk as handled so the clip can still finish

    def _step(self, run: ClipRun, chunk: Any) -> None:
        if run.generation == self._generation_fn():
            tries = run.attempts.get(chunk.chunk_id, 0)
            what = self._describe(run, chunk)
            if tries:
                pause = self.retry_delay * tries
                cause = run.data.get("last_error", {}).get(chunk.chunk_id, "?")
                self._board_do("wait", f"{what} · retry {tries + 1}/{self.attempts} in {pause:.0f}s ({cause})")
                time.sleep(pause)
            self._board_do("busy", what)
            t0 = time.perf_counter()
            try:
                self._embed_fn(run, chunk)
                self._board_do("tick")
            except Exception as e:
                run.data.setdefault("last_error", {})[chunk.chunk_id] = _short(e)
                tries += 1
                run.attempts[chunk.chunk_id] = tries
                requeued = tries < self.attempts
                self._safe(self._on_failure, run, chunk, e, tries, requeued, time.perf_counter() - t0)
                if requeued:
                    run.queue.put((run, chunk))  # back of the queue
                    return
                with run.lock:
                    run.pending.append(chunk)
        self._board_do("idle", self._describe(run, chunk))
        self._resolve(run)

    def _resolve(self, run: ClipRun) -> None:
        with run.lock:
            run.remaining -= 1
            last = run.remaining == 0
        if last:
            self._complete(run)

    @staticmethod
    def _safe(callback: Callable | None, *args: Any) -> None:
        """Call a user callback; whatever it raises is logged, never allowed to kill a thread."""
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            logger.exception("pipeline callback failed")

    def _complete(self, run: ClipRun) -> None:
        try:
            if run.generation == self._generation_fn():
                run.data["pending_count"] = self._finish_fn(run)
            else:
                self._safe(self._on_abort, run.name, None)  # library switched: nothing to record
        except Exception as e:
            logger.error("%s: recording the clip failed: %s", run.name, e)
            self._safe(self._on_abort, run.name, e)
        finally:
            self._release(run.name, run)

    def _drop(self, name: str, error: Exception | None = None) -> None:
        """A clip that never reached the workers: tell the caller, free its name."""
        self._safe(self._on_abort, name, error)
        self._release(name, None)

    def _release(self, name: str, run: ClipRun | None) -> None:
        with self._lock:
            self._inflight.discard(name)
        if run is not None and run.holds_slot:
            run.holds_slot = False
            self._slots.release()
