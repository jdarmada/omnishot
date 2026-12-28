"""Per-thread state board, and its wiring in the pipeline."""

import threading
import time
from types import SimpleNamespace

from backend.lib.pipeline import ClipRun, IngestPipeline
from backend.lib.threadboard import ThreadBoard


def in_thread(name, fn):
    t = threading.Thread(target=fn, name=name)
    t.start()
    t.join()


def test_threads_report_their_own_state_and_unknown_threads_are_ignored():
    clock = [100.0]
    board = ThreadBoard(clock=lambda: clock[0])
    board.register("embed", "EMBED", ["embed-1", "embed-2"], "chunks")
    board.set_queue("embed", lambda: 7)
    in_thread("embed-1", lambda: board.busy("a.mp4 · chunk 1/2"))
    in_thread("embed-2", lambda: board.wait("b.mp4 · retry 2/3 in 4s (429)"))
    in_thread("stranger", lambda: board.busy("ignored"))
    board.busy("main thread is not registered either")
    clock[0] = 103.0
    pool = board.snapshot()["pools"][0]
    assert (pool["id"], pool["label"], pool["size"], pool["busy"], pool["queue"]) == ("embed", "EMBED", 2, 2, 7)
    one, two = pool["threads"]
    assert (one["state"], one["task"], one["elapsed"]) == ("busy", "a.mp4 · chunk 1/2", 3.0)
    assert (two["state"], two["task"]) == ("wait", "b.mp4 · retry 2/3 in 4s (429)")


def test_idle_keeps_what_the_thread_did_last_and_rate_counts_recent_work():
    clock = [0.0]
    board = ThreadBoard(window=60.0, clock=lambda: clock[0])
    board.register("indexer", "INDEXER", ["indexer"], "clips")

    def work():
        board.busy("a.mp4 → flat")
        clock[0] = 32.0  # the request lasts two seconds
        board.tick()
        board.idle("a.mp4  flat ✓")

    clock[0] = 30.0
    in_thread("indexer", work)
    clock[0] = 40.0
    pool = board.snapshot()["pools"][0]
    t = pool["threads"][0]
    assert (t["state"], t["task"], t["last"], t["last_ago"], pool["busy"]) == ("idle", "", "a.mp4  flat ✓", 8.0, 0)
    assert pool["rate_per_min"] == 30.0  # 1 unit in the 2 s it was running; the 8 idle seconds do not count
    clock[0] = 5000.0  # idle for ages: the speed of the work itself does not decay
    assert board.snapshot()["pools"][0]["rate_per_min"] == 30.0


def _drive(board, clock, script):
    """Run ``(time, action)`` steps on the board's single thread named ``t``."""
    def work():
        for at, action in script:
            clock[0] = at
            action()

    in_thread("t", work)


def test_rate_counts_running_time_only_not_waiting_nor_idle():
    clock = [0.0]
    board = ThreadBoard(window=60.0, clock=lambda: clock[0])
    board.register("p", "P", ["t"], "docs")
    _drive(board, clock, [
        (0.0, lambda: board.wait("waiting for work")),  # 10 s waiting
        (10.0, lambda: board.busy("bulk")),
        (12.0, lambda: board.tick(100)),  # 100 docs in 2 s of running
        (12.0, board.idle),
        (60.0, lambda: board.busy("bulk")),  # a long idle stretch in between
        (61.0, lambda: board.tick(100)),
        (61.0, board.idle),
    ])
    clock[0] = 100.0
    assert board.snapshot()["pools"][0]["rate_per_min"] == 200 * 60 / 3  # 200 docs over 3 s running


def test_rate_looks_at_the_last_window_of_running_time():
    clock = [0.0]
    board = ThreadBoard(window=10.0, clock=lambda: clock[0])
    board.register("p", "P", ["t"], "docs")
    _drive(board, clock, [
        (0.0, lambda: board.busy("slow")),
        (10.0, lambda: board.tick(10)),  # slow period: 1 unit/s
        (10.0, board.idle),
        (500.0, lambda: board.busy("fast")),
        (505.0, lambda: board.tick(50)),  # fast period: 10 units/s
        (505.0, board.idle),
    ])
    clock[0] = 600.0
    rate = board.snapshot()["pools"][0]["rate_per_min"]
    # The last 10 s of running = the 5 s of fast work + the last 5 s of the slow period, whose
    # completion (stamped when it finished) falls inside: 60 units over 10 s.
    assert rate == (50 + 10) * 60 / 10


def test_a_pool_runs_while_any_of_its_threads_does():
    clock = [0.0]
    board = ThreadBoard(window=60.0, clock=lambda: clock[0])
    board.register("p", "P", ["a", "b"], "chunks")

    def step(name, at, action):
        def work():
            clock[0] = at
            action()
        in_thread(name, work)

    step("a", 0.0, lambda: board.busy("x"))
    step("b", 2.0, lambda: board.busy("y"))
    step("a", 4.0, lambda: (board.tick(4), board.idle()))
    step("b", 6.0, lambda: (board.tick(6), board.idle()))
    clock[0] = 10.0
    assert board.snapshot()["pools"][0]["rate_per_min"] == 10 * 60 / 6  # 6 s with at least one running, not 4+4


def test_a_failing_queue_callback_does_not_break_the_snapshot():
    board = ThreadBoard()
    board.register("p", "P", ["t"], "x")
    board.set_queue("p", lambda: 1 / 0)
    assert board.snapshot()["pools"][0]["queue"] == 0


def test_pipeline_threads_show_up_on_the_board():
    board = ThreadBoard()
    board.register("chunker", "CHUNKER", ["chunker-1"], "clips")
    board.register("embed", "EMBED", ["embed-1"], "chunks")
    seen: dict = {}
    gate = threading.Event()

    def chunk_fn(name, clip, extra):
        chunks = [SimpleNamespace(chunk_id=f"{name}__{i}") for i in range(2)]
        return ClipRun(name=name, clip=clip, chunks=chunks, todo=list(chunks))

    def embed(run, c):
        seen.setdefault("during", board.snapshot()["pools"][1]["threads"][0])
        gate.wait(5)

    pipe = IngestPipeline(
        chunk_fn=chunk_fn, embed_fn=embed, finish_fn=lambda run: 0, board=board,
        describe=lambda run, c: f"{run.name} · {c.chunk_id}", workers=1, retry_delay=0,
    )
    board.set_queue("embed", lambda: pipe.queue_sizes()["chunks"])
    pipe.start()
    pipe.submit("a.mp4", "a")
    deadline = time.time() + 5
    while "during" not in seen and time.time() < deadline:
        time.sleep(0.01)
    assert seen["during"]["state"] == "busy" and seen["during"]["task"] == "a.mp4 · a.mp4__0"
    gate.set()
    deadline = time.time() + 5
    while pipe.in_flight() and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    chunker, embed_pool = board.snapshot()["pools"]
    assert chunker["threads"][0]["state"] == "idle" and "2 chunks" in chunker["threads"][0]["last"]
    assert embed_pool["threads"][0]["state"] == "idle"
    assert embed_pool["rate_per_min"] > 0 and chunker["rate_per_min"] > 0


def test_a_retry_pause_is_visible_with_its_cause():
    board = ThreadBoard()
    board.register("embed", "EMBED", ["embed-1"], "chunks")
    states = []

    class Boom(Exception):
        response = SimpleNamespace(status_code=429)

    calls = {"n": 0}

    def embed(run, c):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Boom
        return None

    def chunk_fn(name, clip, extra):
        c = SimpleNamespace(chunk_id="x")
        return ClipRun(name=name, clip=clip, chunks=[c], todo=[c])

    pipe = IngestPipeline(
        chunk_fn=chunk_fn, embed_fn=embed, finish_fn=lambda run: 0, board=board, workers=1, retry_delay=0.2,
    )
    pipe.start()
    pipe.submit("a.mp4", "a")
    deadline = time.time() + 5
    while time.time() < deadline and pipe.in_flight():
        t = board.snapshot()["pools"][0]["threads"][0]
        if t["state"] == "wait":
            states.append(t["task"])
        time.sleep(0.01)
    assert any("retry 2/3 in 0s (429)" in s for s in states)
