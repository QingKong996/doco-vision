"""Process ordered batches with one copy of the model per worker."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
import multiprocessing as mp
import sys

import cv2
from threadpoolctl import threadpool_limits


def _setup(fn):
    global _run
    _run = fn
    cv2.setNumThreads(1)
    threadpool_limits(limits=1, user_api="blas")


def _batch(paths):
    return list(map(_run, paths))


def map_images(fn, paths, workers, **kwargs):
    task = partial(fn, **kwargs)
    if workers == 1:
        yield from map(task, paths)
        return
    # Forking with an active OpenCV thread pool can leave a child waiting on inherited locks.
    context = mp.get_context("forkserver" if sys.platform == "linux" else "spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_setup, initargs=(task,)) as pool:
        # Bound the feature queue while the consumer solves a large linear system.
        pending = deque()
        for group in batched(paths, 4):
            pending.append(pool.submit(_batch, group))
            if len(pending) >= 3*workers:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()
