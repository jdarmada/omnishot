"""Threaded ingestion pipeline: a few chunker threads feeding a pool of embedding workers.

    submit() ─▶ [clip queue] ─▶ chunkers (CPU bound) ─▶ [chunk queue] ─▶ N embedding workers
                                                                              │
                              finish_fn(run), once every chunk of a clip is resolved ◀┘

* A chunker plans a clip (``chunk_fn``: scenes and chunks, nothing written yet), then writes
  its chunk files one by one (``extract_fn``) and queues each chunk for embedding as soon
  as its file exists: the workers never wait for a whole clip to be cut.
* Chunkers pause while ``max_ready`` chunks are waiting for a worker, which bounds the disk
  and CPU used ahead of the embedding, whatever the length of the clips.
* The workers embed one chunk each (``embed_fn``). A chunk that fails goes back to the
  end of the queue, up to ``attempts`` tries with a growing pause, then is left pending.
  A rate limit (429) lowers the number of simultaneous requests, which then creeps back up.
* When a clip has no chunk left to resolve, ``finish_fn`` records it. Indexing into
  Elasticsearch is not done here: ``finish_fn`` is expected to hand the clip over.
* ``generation_fn`` returns the current library generation; work started under an older
  one (the library was switched meanwhile) is dropped instead of recorded.

Threading only: ``chunk_fn`` is CPU / subprocess bound and ``embed_fn`` waits on the
network, so the GIL is not the limit.
"""

from __future__ import annotations

import logging
import os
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


def default_chunk_workers() -> int:
    """Chunker threads for this machine: ffmpeg and scene detection are CPU bound."""
    return max(1, min(4, (os.cpu_count() or 4) // 4))


class Concurrency:
    """How many embedding requests may run at once: halved on a rate limit, +1 after a streak.

    ``limit`` never goes above ``ceiling`` (the pool size) nor below 1.
    """

    def __init__(self, ceiling: int, ramp: int = 8) -> None:
        self.ceiling = max(1, ceiling)
        self.limit = self.ceiling
        self.ramp = ramp  # successes in a row before one more request is allowed
        self._active = 0
        self._streak = 0
        self._cond = threading.Condition()

    def acquire(self) -> None:
        with self._cond:
            while self._active >= self.limit:
                self._cond.wait()
            self._active += 1

    def release(self, outcome: str | None = None) -> str | None:
        """Give the permit back; ``outcome`` is ``"ok"``, ``"rate_limited"`` or None (other failure).

        Returns a short message when the limit changed.
        """
        message = None
        with self._cond:
            self._active -= 1
            if outcome == "rate_limited":
                self._streak = 0
                lowered = max(1, self.limit // 2)
                if lowered != self.limit:
                    message = f"rate limited: embedding concurrency {self.limit} → {lowered}"
                    self.limit = lowered
            elif outcome == "ok":
                self._streak += 1
                if self._streak >= self.ramp and self.limit < self.ceiling:
                    self._streak = 0
                    self.limit += 1
                    message = f"embedding concurrency back to {self.limit}"
            self._cond.notify_all()
        return message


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
    queue: Any = None  # where this run's chunks wait (the pool's, or a private one when run inline)


class IngestPipeline:
    def __init__(
        self,
        *,
        chunk_fn: Callable[[str, Any, dict], ClipRun],
        extract_fn: Callable[[ClipRun, Any], None] | None = None,
        embed_fn: Callable[[ClipRun, Any], None],
        finish_fn: Callable[[ClipRun], int],
        generation_fn: Callable[[], int] = lambda: 0,
        on_failure: Callable[[ClipRun, Any, Exception, int, bool, float], None] | None = None,
        on_abort: Callable[[str, Exception | None], None] | None = None,
        board: Any = None,
        describe: Callable[[ClipRun, Any], str] | None = None,
        workers: int = 3,
        chunk_workers: int | None = None,
        max_ready: int = 200,
        attempts: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        self._chunk_fn, self._embed_fn, self._finish_fn = chunk_fn, embed_fn, finish_fn
        self._extract_fn = extract_fn
        self._generation_fn = generation_fn
        self._on_failure, self._on_abort = on_failure, on_abort
        self._board = board  # optional ThreadBoard: what each thread is doing
        self._describe = describe or (lambda run, chunk: f"{run.name} · {chunk.chunk_id}")
        self.workers = max(1, workers)
        self.chunk_workers = max(1, chunk_workers if chunk_workers is not None else default_chunk_workers())
        self.max_ready = max(1, max_ready)
        self.concurrency = Concurrency(self.workers)
        self.attempts = attempts
        self.retry_delay = retry_delay  # attribute: tests and callers may change it
        self._clips: queue.Queue = queue.Queue()
        self._tasks: queue.Queue = queue.Queue()
        self._inflight: set[str] = set()
        self._lock = threading.Lock()
        self._started = False

    # -- public -----------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for i in range(self.chunk_workers):
            threading.Thread(target=self._chunker, name=f"chunker-{i + 1}", daemon=True).start()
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
        run.queue = sink if sink is not None else self._tasks
        todo = {c.chunk_id for c in run.todo}
        run.remaining = len(todo) + 1  # the extra one is the chunker's own, released after the loop
        unresolved = len(todo)
        for chunk in run.chunks:
            if generation != self._generation_fn():
                break  # library switched: stop cutting, the rest is dropped
            queued = chunk.chunk_id in todo
            if queued and sink is None:
                self._wait_for_room()
            try:
                if self._extract_fn is not None:
                    self._extract_fn(run, chunk)
            except Exception as e:
                logger.error("%s: extracting %s failed: %s", name, chunk.chunk_id, e)
                with run.lock:
                    run.pending.append(chunk)
                if queued:
                    unresolved -= 1
                    self._resolve(run)
                continue
            if queued:
                unresolved -= 1
                run.queue.put((run, chunk))
        if unresolved:  # stopped early: those chunks will never be queued
            self._resolve(run, unresolved)
        self._resolve(run)
        return run

    def _wait_for_room(self) -> None:
        """Hold the chunker while enough chunks are already waiting for an embedding worker."""
        if self._tasks.qsize() < self.max_ready:
            return
        self._board_do("wait", f"{self._tasks.qsize()} chunks ready, waiting for the embedding pool")
        while self._tasks.qsize() >= self.max_ready:
            time.sleep(0.05)
        self._board_do("busy", "cutting chunks")

    def _chunker(self) -> None:
        while True:
            name, clip, extra, generation = self._clips.get()
            self._board_do("busy", f"{name} · planning")
            try:
                run = self._chunk(name, clip, extra, generation)
            except Exception:  # a bug here must not kill the thread
                logger.exception("%s: unexpected chunker error", name)
                self._release(name)
                run = None
            if run is None:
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
            self.concurrency.acquire()
            self._board_do("busy", what)
            t0 = time.perf_counter()
            outcome = None
            try:
                self._embed_fn(run, chunk)
                outcome = "ok"
                self._board_do("tick")
            except Exception as e:
                outcome = "rate_limited" if _short(e) == "429" else None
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
            finally:
                self._release_permit(outcome)
        self._board_do("idle", self._describe(run, chunk))
        self._resolve(run)

    def _release_permit(self, outcome: str | None) -> None:
        message = self.concurrency.release(outcome)
        if message:
            (logger.warning if "rate limited" in message else logger.info)(message)

    def _resolve(self, run: ClipRun, count: int = 1) -> None:
        with run.lock:
            run.remaining -= count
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
            self._release(run.name)

    def _drop(self, name: str, error: Exception | None = None) -> None:
        """A clip that never reached the workers: tell the caller, free its name."""
        self._safe(self._on_abort, name, error)
        self._release(name)

    def _release(self, name: str) -> None:
        with self._lock:
            self._inflight.discard(name)
