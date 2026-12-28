"""Threaded ingestion pipeline: chunker thread, embedding pool, completion."""

import threading
import time
from types import SimpleNamespace

import pytest

from backend.lib.embed_jina import JinaClient
from backend.lib.pipeline import ClipRun, Concurrency, IngestPipeline, default_chunk_workers


def wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def make_chunker(n_chunks=4, log=None):
    def chunk_fn(name, clip, extra):
        if log is not None:
            log.append(name)
        chunks = [SimpleNamespace(chunk_id=f"{name}__{i}") for i in range(n_chunks)]
        return ClipRun(name=name, clip=clip, chunks=chunks, todo=list(chunks))

    return chunk_fn


def build(**kw):
    finished, aborted = [], []

    def record(run):
        finished.append((run.name, sorted(c.chunk_id for c in run.pending)))
        return len(run.pending)

    pipe = IngestPipeline(
        chunk_fn=kw.pop("chunk_fn", make_chunker()),
        embed_fn=kw.pop("embed_fn", lambda run, c: None),
        finish_fn=kw.pop("finish_fn", record),
        on_abort=lambda name, err: aborted.append((name, err)),
        retry_delay=0,
        **kw,
    )
    pipe.start()
    return pipe, finished, aborted


def test_every_chunk_is_embedded_by_the_pool_and_each_clip_finishes_once():
    embedded, lock = [], threading.Lock()

    def embed(run, c):
        with lock:
            embedded.append(c.chunk_id)

    pipe, finished, _ = build(embed_fn=embed)
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        assert pipe.submit(name, name)
    assert wait_until(lambda: len(finished) == 3 and not pipe.in_flight())
    assert sorted(embedded) == sorted(f"{n}__{i}" for n in ("a.mp4", "b.mp4", "c.mp4") for i in range(4))
    assert sorted(f[0] for f in finished) == ["a.mp4", "b.mp4", "c.mp4"]
    assert all(f[1] == [] for f in finished)


def test_pool_embeds_in_parallel_but_never_beyond_its_size():
    live = peak = 0
    lock = threading.Lock()

    def embed(run, c):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.05)
        with lock:
            live -= 1

    pipe, finished, _ = build(embed_fn=embed, chunk_fn=make_chunker(12), workers=3)
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: len(finished) == 1)
    assert peak == 3


def test_chunks_are_queued_as_soon_as_they_are_cut_not_after_the_whole_clip():
    cut, embedded = [], []
    release = threading.Event()

    def extract(run, c):
        if c.chunk_id.endswith("__2"):
            release.wait(5)  # the third chunk takes a long time to cut
        cut.append(c.chunk_id)

    def embed(run, c):
        embedded.append(c.chunk_id)

    pipe, finished, _ = build(chunk_fn=make_chunker(4), extract_fn=extract, embed_fn=embed)
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: len(embedded) == 2)  # embedding started while the clip is still being cut
    assert not finished
    release.set()
    assert wait_until(lambda: finished)
    assert cut == [f"a.mp4__{i}" for i in range(4)]
    assert sorted(embedded) == cut


def test_chunker_pauses_while_enough_chunks_wait_for_a_worker():
    cut = []
    gate = threading.Event()
    pipe, finished, _ = build(
        chunk_fn=make_chunker(10), extract_fn=lambda run, c: cut.append(c.chunk_id),
        embed_fn=lambda run, c: gate.wait(5), workers=1, chunk_workers=1, max_ready=3,
    )
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: len(cut) >= 4)
    time.sleep(0.2)
    assert len(cut) == 4  # one being embedded + three waiting, then the chunker holds
    gate.set()
    assert wait_until(lambda: finished)
    assert len(cut) == 10


def test_a_chunk_that_cannot_be_cut_is_left_pending_and_the_clip_still_finishes():
    def extract(run, c):
        if c.chunk_id.endswith("__1"):
            raise RuntimeError("ffmpeg exploded")

    embedded = []
    pipe, finished, _ = build(
        chunk_fn=make_chunker(3), extract_fn=extract, embed_fn=lambda r, c: embedded.append(c.chunk_id)
    )
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: finished)
    assert finished == [("a.mp4", ["a.mp4__1"])]
    assert sorted(embedded) == ["a.mp4__0", "a.mp4__2"]


def test_a_clip_with_everything_cached_finishes_only_after_its_files_are_cut():
    cut = []

    def cached(name, clip, extra):
        chunks = [SimpleNamespace(chunk_id=f"x{i}") for i in range(3)]
        return ClipRun(name=name, clip=clip, chunks=chunks, todo=[])

    pipe, finished, _ = build(chunk_fn=cached, extract_fn=lambda run, c: cut.append(c.chunk_id))
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: finished)
    assert cut == ["x0", "x1", "x2"]


def test_several_chunker_threads_cut_clips_in_parallel():
    live = peak = 0
    lock = threading.Lock()

    def extract(run, c):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.05)
        with lock:
            live -= 1

    pipe, finished, _ = build(chunk_fn=make_chunker(3), extract_fn=extract, chunk_workers=3)
    for n in range(3):
        pipe.submit(f"{n}.mp4", n)
    assert wait_until(lambda: len(finished) == 3)
    assert peak >= 2


def test_rate_limit_lowers_the_concurrency_then_it_recovers():
    conc = Concurrency(4, ramp=2)
    conc.acquire()
    assert "4 → 2" in conc.release("rate_limited")
    assert conc.limit == 2
    conc.acquire()
    conc.release("rate_limited")
    conc.acquire()
    conc.release("rate_limited")
    assert conc.limit == 1  # never below one
    for _ in range(2):
        conc.acquire()
        conc.release("ok")
    assert conc.limit == 2
    for _ in range(40):
        conc.acquire()
        conc.release("ok")
    assert conc.limit == 4  # never above the pool size


def test_the_pool_embeds_one_at_a_time_after_a_429_burst():
    live = peak = 0
    lock = threading.Lock()
    state = {"fails": 3}

    class RateLimited(Exception):
        response = SimpleNamespace(status_code=429)

    def embed(run, c):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.02)
        with lock:
            live -= 1
            if state["fails"]:
                state["fails"] -= 1
                raise RateLimited()

    pipe, finished, _ = build(embed_fn=embed, chunk_fn=make_chunker(6), workers=4, attempts=5)
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: finished)
    assert pipe.concurrency.limit < 4


def test_default_chunker_threads_follow_the_cpu_count(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 16)
    assert default_chunk_workers() == 4
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    assert default_chunk_workers() == 1
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert default_chunk_workers() == 1


def test_a_failing_chunk_goes_back_in_the_queue_and_is_left_pending_after_its_attempts():
    calls = []

    def embed(run, c):
        calls.append(c.chunk_id)
        if c.chunk_id.endswith("__1"):
            raise RuntimeError("500")

    failures = []
    pipe, finished, _ = build(embed_fn=embed, chunk_fn=make_chunker(3), workers=1, attempts=3)
    pipe._on_failure = lambda run, c, e, n, requeued, elapsed: failures.append((c.chunk_id, n, requeued))
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: finished)
    assert failures == [("a.mp4__1", 1, True), ("a.mp4__1", 2, True), ("a.mp4__1", 3, False)]
    # requeued at the back: the healthy chunks are not held up behind it
    assert calls == ["a.mp4__0", "a.mp4__1", "a.mp4__2", "a.mp4__1", "a.mp4__1"]
    assert finished == [("a.mp4", ["a.mp4__1"])]


def test_a_chunk_that_recovers_is_not_pending():
    state = {"fails": 1}

    def embed(run, c):
        if state["fails"]:
            state["fails"] -= 1
            raise RuntimeError("429")

    pipe, finished, _ = build(embed_fn=embed, chunk_fn=make_chunker(1), workers=1)
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: finished)
    assert finished == [("a.mp4", [])]


def test_clip_without_chunks_to_embed_finishes_straight_away():
    def cached(name, clip, extra):
        return ClipRun(name=name, clip=clip, chunks=[SimpleNamespace(chunk_id="x")], todo=[])

    pipe, finished, _ = build(chunk_fn=cached)
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: finished)
    assert not pipe.in_flight()


def test_same_clip_is_not_queued_twice_until_it_is_done():
    gate = threading.Event()
    pipe, finished, _ = build(embed_fn=lambda run, c: gate.wait(5))
    assert pipe.submit("a.mp4", "a")
    assert not pipe.submit("a.mp4", "a")
    assert pipe.in_flight() == {"a.mp4"}
    gate.set()
    assert wait_until(lambda: finished and not pipe.in_flight())
    assert pipe.submit("a.mp4", "a")  # free again


def test_chunking_error_frees_the_clip_and_is_reported():
    def boom(name, clip, extra):
        raise RuntimeError("ffmpeg exploded")

    pipe, finished, aborted = build(chunk_fn=boom)
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: aborted and not pipe.in_flight())
    assert aborted[0][0] == "a.mp4" and "ffmpeg" in str(aborted[0][1])
    assert finished == []
    assert pipe.submit("b.mp4", "b")  # the chunker survived and its slot was given back


def test_work_of_a_previous_library_generation_is_dropped():
    generation = [0]
    gate = threading.Event()
    embedded = []

    def embed(run, c):
        gate.wait(5)
        embedded.append(c.chunk_id)

    finished, aborted = [], []
    pipe = IngestPipeline(
        chunk_fn=make_chunker(3), embed_fn=embed, finish_fn=lambda run: finished.append(run.name) or 0,
        generation_fn=lambda: generation[0], on_abort=lambda n, e: aborted.append((n, e)),
        workers=1, retry_delay=0,
    )
    pipe.start()
    pipe.submit("a.mp4", "a")
    assert wait_until(lambda: pipe.in_flight())
    time.sleep(0.1)
    generation[0] = 1  # the library was switched while a chunk was embedding
    gate.set()
    assert wait_until(lambda: aborted and not pipe.in_flight())
    assert finished == []  # nothing is recorded for the old library
    assert aborted == [("a.mp4", None)]
    assert len(embedded) == 1  # the remaining chunks were skipped, not embedded


def test_run_sync_processes_one_clip_inline_and_reports_pending():
    def embed(run, c):
        if c.chunk_id.endswith("__0"):
            raise RuntimeError("nope")

    finished = []
    pipe = IngestPipeline(
        chunk_fn=make_chunker(2), embed_fn=embed,
        finish_fn=lambda run: finished.append(run.name) or len(run.pending), attempts=2, retry_delay=0,
    )
    assert pipe.run_sync("a.mp4", "a") == 1
    assert finished == ["a.mp4"] and not pipe.in_flight()


def test_jina_client_keeps_one_session_per_thread(monkeypatch):
    client = JinaClient(api_key="k")
    sessions = {}

    def grab(label):
        sessions[label] = (client.session, client.session)

    threads = [threading.Thread(target=grab, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
        t.join()
    assert all(a is b for a, b in sessions.values())  # stable inside a thread
    assert sessions[0][0] is not sessions[1][0]  # distinct across threads
    assert sessions[0][0].headers["Authorization"] == "Bearer k"


@pytest.mark.parametrize(
    ("status", "headers", "attempt", "expected"),
    [(429, {"Retry-After": "7"}, 0, 7.0), (429, {}, 1, 10.0), (429, {"Retry-After": "999"}, 0, 30.0),
     (500, {}, 0, 1), (503, {}, 2, 4)],
)
def test_jina_wait_honours_retry_after_and_backs_off(status, headers, attempt, expected):
    response = SimpleNamespace(status_code=status, headers=headers)
    assert JinaClient._wait(response, attempt) == expected


def test_clip_submitted_under_an_old_generation_is_dropped():
    generation = [1]
    finished, aborted = [], []
    pipe = IngestPipeline(
        chunk_fn=make_chunker(1), embed_fn=lambda run, c: None,
        finish_fn=lambda run: finished.append(run.name) or 0,
        generation_fn=lambda: generation[0], on_abort=lambda n, e: aborted.append((n, e)), retry_delay=0,
    )
    pipe.start()
    pipe.submit("a.mp4", "a", generation=0)  # scanned before the library was switched
    assert wait_until(lambda: aborted and not pipe.in_flight())
    assert finished == [] and aborted == [("a.mp4", None)]


def test_a_callback_that_raises_does_not_kill_the_threads():
    def bad_failure(*args):
        raise ValueError("boom")

    def embed(run, c):
        raise RuntimeError("500")

    finished = []
    pipe = IngestPipeline(
        chunk_fn=make_chunker(2), embed_fn=embed, finish_fn=lambda run: finished.append(run.name) or 0,
        on_failure=bad_failure, workers=1, attempts=1, retry_delay=0,
    )
    pipe.start()
    pipe.submit("a.mp4", "a")
    pipe.submit("b.mp4", "b")
    assert wait_until(lambda: len(finished) == 2 and not pipe.in_flight())
