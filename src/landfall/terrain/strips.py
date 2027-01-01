"""Works on the land strip by strip. All of a large region at once takes many times the memory of its land.

A strip is given along with the rows beside it, as far as they matter for it, so what comes out is the same."""

import os
from concurrent.futures import ThreadPoolExecutor

from .progress import counted, nothing

ROWS = 1024
AT_ONCE = max(min((os.cpu_count() or 2) // 2, 4), 1)  # Each needs memory of its own


def each(rows, margin, work, progress=nothing, height=None, at_once=AT_ONCE):
    """Calls `work(wide, inner, strip)` for every strip. `wide` are its rows and up to `margin` more on either side,
    `inner` is where the strip lies in those, and `strip` where it lies in the land. Several run at the same time, so
    each may only write to its own rows, and must not read what the others write."""
    height = height or ROWS

    def run(first):
        last = min(first + height, rows)
        low, high = max(first - margin, 0), min(last + margin, rows)
        work(slice(low, high), slice(first - low, last - low), slice(first, last))

    starts = range(0, rows, height)
    with ThreadPoolExecutor(min(at_once, AT_ONCE)) as pool:
        done = pool.map(run, starts)
        for _ in counted(starts, progress, "strips of land"):
            next(done)
