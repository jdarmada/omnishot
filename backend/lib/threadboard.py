"""What every pipeline thread is doing right now, grouped by pool.

Threads report through the module-level helpers of a ``ThreadBoard`` from their own
thread (``busy`` / ``wait`` / ``idle`` / ``error`` / ``tick``); the board knows which pool
a thread belongs to from the names registered up front, and ignores any other thread
(the inline test runs, for instance). ``snapshot()`` feeds ``GET /api/progress``.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

BUSY, WAIT, IDLE, ERROR = "busy", "wait", "idle", "error"


@dataclass
class _Thread:
    pool: str
    state: str = IDLE
    task: str = ""
    since: float = 0.0
    last: str = ""
    last_at: float = 0.0


@dataclass
class _Pool:
    label: str
    unit: str
    threads: list[str]
    queue: Callable[[], int] | None = None
    done: deque = field(default_factory=deque)  # (time, count) of finished work, for the rate
    spans: deque = field(default_factory=deque)  # (start, end) of the periods a thread was running
    active_since: float | None = None  # start of the current period, while a thread is running


class ThreadBoard:
    """``window`` is how many seconds of *running* time the rate is measured over (idle time never counts)."""

    def __init__(self, window: float = 60.0, clock: Callable[[], float] = time.time) -> None:
        self._lock = threading.Lock()
        self._pools: dict[str, _Pool] = {}
        self._threads: dict[str, _Thread] = {}
        self._window = window
        self._clock = clock

    def register(self, pool: str, label: str, threads: Iterable[str], unit: str) -> None:
        with self._lock:
            names = list(threads)
            self._pools[pool] = _Pool(label=label, unit=unit, threads=names)
            for name in names:
                self._threads[name] = _Thread(pool=pool)

    def set_queue(self, pool: str, size: Callable[[], int]) -> None:
        self._pools[pool].queue = size

    # -- reported by the threads themselves ---------------------------------

    def _mine(self) -> _Thread | None:
        return self._threads.get(threading.current_thread().name)

    def _running(self, pool: _Pool) -> int:
        return sum(1 for name in pool.threads if self._threads[name].state == BUSY)

    def _transition(self, t: _Thread, state: str, now: float) -> None:
        """Move a thread to ``state``, opening or closing its pool's running period as needed."""
        pool = self._pools[t.pool]
        before = self._running(pool)
        t.state = state
        after = self._running(pool)
        if not before and after:
            pool.active_since = now
        elif before and not after and pool.active_since is not None:
            pool.spans.append((pool.active_since, now))
            pool.active_since = None

    def _set(self, state: str, task: str) -> None:
        with self._lock:
            t = self._mine()
            if t is None:
                return
            now = self._clock()
            if state != t.state or not t.since:
                t.since = now
            self._transition(t, state, now)
            t.task = task

    def busy(self, task: str) -> None:
        self._set(BUSY, task)

    def wait(self, task: str) -> None:
        self._set(WAIT, task)

    def error(self, task: str) -> None:
        self._set(ERROR, task)

    def idle(self, last: str | None = None) -> None:
        with self._lock:
            t = self._mine()
            if t is None:
                return
            now = self._clock()
            if last is not None:
                t.last, t.last_at = last, now
            self._transition(t, IDLE, now)
            t.task, t.since = "", now

    def tick(self, count: int = 1) -> None:
        """``count`` units of work finished by this thread's pool (feeds the rate)."""
        with self._lock:
            t = self._mine()
            if t is not None:
                self._pools[t.pool].done.append((self._clock(), count))

    def _rate(self, pool: _Pool, now: float) -> float:
        """Units per minute over the last ``window`` seconds the pool was *running*.

        Time spent idle or waiting (for work, a retry, a free slot) is left out, so the figure
        is the speed of the work itself, and it stays put while nothing runs.
        """
        spans = list(pool.spans)
        if pool.active_since is not None:
            spans.append((pool.active_since, now))
        active, start = 0.0, None
        for a, b in reversed(spans):
            take = min(b - a, self._window - active)
            active += take
            start = b - take
            if active >= self._window:
                break
        if start is None:
            return 0.0
        done = sum(n for at, n in pool.done if at >= start)
        # Forget what can no longer be inside the window.
        while len(pool.spans) > 1 and pool.spans[0][1] < start:
            pool.spans.popleft()
        while pool.done and pool.done[0][0] < start:
            pool.done.popleft()
        return done * 60.0 / max(active, 1.0)

    # -- read side -----------------------------------------------------------

    def snapshot(self) -> dict:
        now = self._clock()
        out = []
        with self._lock:
            for pid, pool in self._pools.items():
                threads = []
                for name in pool.threads:
                    t = self._threads[name]
                    threads.append({
                        "name": name,
                        "state": t.state,
                        "task": t.task,
                        "elapsed": round(now - t.since, 1) if t.since and t.state != IDLE else 0.0,
                        "last": t.last,
                        "last_ago": round(now - t.last_at, 1) if t.last_at else None,
                    })
                out.append({
                    "id": pid,
                    "label": pool.label,
                    "unit": pool.unit,
                    "size": len(threads),
                    "busy": sum(1 for x in threads if x["state"] in (BUSY, WAIT)),
                    "rate_per_min": round(self._rate(pool, now), 2),
                    "threads": threads,
                    "_queue": pool.queue,
                })
        for pool in out:  # outside the lock: the queue callbacks take their own
            fn = pool.pop("_queue")
            try:
                pool["queue"] = int(fn()) if fn else 0
            except Exception:
                pool["queue"] = 0
        return {"pools": out}
