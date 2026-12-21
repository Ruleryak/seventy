"""The guard of every test (conftest.stall_limit): a test whose main thread waits too long fails with a TimeoutError
and the stacks of all threads, and an outer limit keeps running after an inner one."""

import signal
import threading
import time

import pytest
from conftest import stall_limit


def test_a_stalled_wait_fails_after_the_limit(capfd):
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="longer than 0.3 s"):
        with stall_limit(0.3):
            threading.Event().wait(30)
    assert time.monotonic() - started < 5
    assert "most recent call first" in capfd.readouterr().err


def test_the_outer_limit_continues_after_an_inner_one():
    with stall_limit(100):
        with stall_limit(50):
            pass
        left = signal.getitimer(signal.ITIMER_REAL)[0]
        assert 90 < left <= 100
    with stall_limit(0):
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
