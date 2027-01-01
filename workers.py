"""Process each image with one copy of the model per worker."""

from functools import partial
import multiprocessing as mp

import cv2
from threadpoolctl import threadpool_limits


def _setup(fn):
    global _run
    _run = fn
    cv2.setNumThreads(1)
    threadpool_limits(limits=1, user_api="blas")


def _one(path):
    return _run(path)


def map_images(fn, paths, workers, **kwargs):
    task = partial(fn, **kwargs)
    if workers == 1:
        yield from map(task, paths)
        return
    with mp.Pool(workers, initializer=_setup, initargs=(task,)) as pool:
        yield from pool.imap(_one, paths, chunksize=4)
