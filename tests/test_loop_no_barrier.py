"""run_forever must not make every job wait for the slowest one in flight.

tick() joins its pool before returning, so under a loop of tick() calls a long
`run` phase (a 20 minute training job) held every other job's next phase AND
every job submitted meanwhile until it returned. Seen live 2026-11-25: a
2-node rccl-tests job submitted while a Qwen SFT run was mid-way sat in
`submitted` with both of its (idle) nodes free. pump() has no such barrier.
"""
from __future__ import annotations

import threading
import time

from conftest import FakeAdapter, assert_pool_returned, states

from reconciler.states import JobState

PROMOTED = JobState.PROMOTED.value


class BlockingRun(FakeAdapter):
    """`run` of the job named `slow` blocks until released."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()
        self.slow_running = threading.Event()
        self.slow_run_entries = 0

    def run(self, nodes, job_id, spec, plan=None):
        if spec.name == "slow":
            self.slow_run_entries += 1
            self.slow_running.set()
            assert self.release.wait(10), "slow run was never released"
        return super().run(nodes, job_id, spec, plan)


def _wait_for(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_job_submitted_during_a_long_run_completes_before_it(store, seed, make_reconciler, spec):
    seed(cpu=2)
    adapter = BlockingRun()
    rec, _ = make_reconciler(adapter)
    slow = rec.submit(spec(name="slow"))

    stop = threading.Event()
    loop = threading.Thread(target=rec.run_forever, kwargs={"interval": 0.01, "stop": stop})
    loop.start()
    try:
        assert adapter.slow_running.wait(10), "slow job never reached run"
        # Submitted AFTER the slow run started: under the tick() barrier it could
        # not even be claimed until the slow run returned.
        fast = rec.submit(spec(name="fast"))
        assert _wait_for(lambda: states(store)[fast] == PROMOTED), \
            f"fast job stuck behind the slow run: {states(store)}"
        assert states(store)[slow] == JobState.RUNNING.value
    finally:
        adapter.release.set()
        assert _wait_for(lambda: states(store)[slow] == PROMOTED)
        stop.set()
        loop.join(10)
    assert not loop.is_alive()
    assert_pool_returned(store)


def test_pump_never_starts_two_phases_of_one_job(store, seed, make_reconciler, spec):
    seed(cpu=2)
    adapter = BlockingRun()
    rec, _ = make_reconciler(adapter)
    slow = rec.submit(spec(name="slow"))
    stop = threading.Event()
    loop = threading.Thread(target=rec.run_forever, kwargs={"interval": 0.01, "stop": stop})
    loop.start()
    try:
        assert adapter.slow_running.wait(10)
        time.sleep(0.2)  # ~20 loop passes while the run phase is in flight
        assert adapter.slow_run_entries == 1
    finally:
        adapter.release.set()
        _wait_for(lambda: states(store)[slow] == PROMOTED)
        stop.set()
        loop.join(10)
    assert adapter.slow_run_entries == 1
    assert adapter.phases_for(slow).count("run") == 1


def test_a_job_behind_more_waiting_jobs_than_workers_still_runs(store, seed, make_reconciler, spec):
    """Jobs that can only wait (here: pinned to a node that does not exist) sit
    AHEAD of a runnable one in the store, and outnumber the workers. A loop that
    stopped starting phases at max_workers in-flight handed every slot to those
    same head-of-list waiters on every pass, and the runnable job behind them
    never started. Seen live 2026-11-25: an MI355X job sat untouched behind ~20
    MI325X jobs waiting for their pinned nodes."""
    seed(cpu=1)
    rec, _ = make_reconciler(FakeAdapter(), max_workers=2, capacity_wait_timeout=3600)
    for i in range(6):
        rec.submit(spec(name=f"waiter{i}", params={"node_name": "no-such-node"}))
    runnable = rec.submit(spec(name="runnable"))

    stop = threading.Event()
    loop = threading.Thread(target=rec.run_forever, kwargs={"interval": 0.01, "stop": stop})
    loop.start()
    try:
        assert _wait_for(lambda: states(store)[runnable] == PROMOTED), \
            f"runnable job starved behind waiters: {states(store)[runnable]}"
    finally:
        stop.set()
        loop.join(10)
    assert not loop.is_alive()
