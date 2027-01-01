"""Numeric checkpoints for long-running fits and image feature batches."""

from itertools import islice
import logging
import os
from zipfile import BadZipFile

import numpy as np

from workers import map_images


def load(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def save(path, arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def checkpoint(path, build):
    if path.is_file():
        try:
            result = load(path)
        except (ValueError, EOFError, BadZipFile):
            logging.warning("Rebuilding incomplete checkpoint %s", path)
        else:
            logging.info("Reusing completed fit %s", path.name)
            return result
    result = build()
    save(path, result)
    return result


def _pack(rows):
    arrays = {"lengths": np.array([-1 if r is None else len(r) for r in rows])}
    for i, row in enumerate(rows):
        if row is not None:
            for j, value in enumerate(row):
                if value is not None:
                    arrays[f"{i}_{j}"] = value
    return arrays


def _unpack(arrays):
    for i, n in enumerate(arrays["lengths"]):
        yield None if n < 0 else tuple(arrays.get(f"{i}_{j}") for j in range(n))


def features(fn, items, workers, cache=None, **kwargs):
    """Resume an ordered stream of tuples of numeric arrays at a completed batch."""
    if cache is None:
        yield from map_images(fn, items, workers, **kwargs)
        return
    cache.mkdir(parents=True, exist_ok=True)
    items = list(items)
    size = 128
    remaining = None
    for start in range(0, len(items), size):
        path = cache / f"{start}.npz"
        if remaining is None and path.is_file():
            try:
                block = load(path)
                if len(block["lengths"]) == min(size, len(items)-start):
                    yield from _unpack(block)
                    continue
            except (KeyError, ValueError, EOFError, BadZipFile):
                logging.warning("Incomplete feature batch %s", path)
        if remaining is None:
            if start:
                logging.info("Resuming %s after %d/%d images", cache.name, start, len(items))
            remaining = map_images(fn, items[start:], workers, **kwargs)
        batch = list(islice(remaining, size))
        save(path, _pack(batch))
        yield from batch
