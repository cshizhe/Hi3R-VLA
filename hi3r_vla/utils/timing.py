"""Optional wall-clock counters without device synchronization."""

from contextlib import contextmanager
from time import perf_counter


@contextmanager
def record_time(timings: dict | None, name: str):
    """Accumulate elapsed seconds and call counts, including failed calls."""
    if timings is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        counter = timings.setdefault(name, {"seconds": 0.0, "count": 0})
        counter["seconds"] += perf_counter() - start
        counter["count"] += 1
