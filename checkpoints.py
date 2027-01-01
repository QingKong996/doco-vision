"""Numeric checkpoints for long-running fits and image feature batches."""

from hashlib import file_digest, sha256
from itertools import islice
import json
import logging
import os
from pathlib import Path
from time import perf_counter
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


def fingerprint(paths, *, model=None, options=()):
    key = sha256(bytes(options))
    if model is not None:
        with model.open("rb") as stream:
            key.update(file_digest(stream, "sha256").digest())
    for path in paths:
        key.update(str(path.resolve()).encode())
        key.update(str(path.stat().st_mtime_ns).encode())
        if model is None:
            xml = path.parent.parent / "Annotations" / path.with_suffix(".xml").name
            key.update(str(xml.stat().st_mtime_ns).encode())
    for source in sorted(Path(__file__).parent.glob("*.py")):
        if not source.name.startswith("test_"):
            key.update(source.read_bytes())
    return key.hexdigest()[:20]


def score(paths, predict, cache=None):
    data, elapsed = {}, 0.
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        for offset in range(0, len(paths), 128):
            path = cache / f"{offset}.json"
            if not path.is_file():
                break
            try:
                part = json.loads(path.read_text())
                if list(part["images"]) != [p.stem for p in paths[offset:offset+128]]:
                    break
                elapsed += float(part["seconds"])
                data.update(part["images"])
            except (ValueError, TypeError, KeyError):
                logging.warning("Rescoring incomplete validation batch %s", path)
                break
    resumed = len(data)
    if resumed:
        logging.info("Reusing validation predictions for %d/%d images", resumed, len(paths))
    remaining = paths[resumed:]
    start = perf_counter()
    batches = iter(predict(remaining))
    for offset in range(0, len(remaining), 128):
        batch = remaining[offset:offset+128]
        images = dict(zip((p.stem for p in batch), islice(batches, len(batch)), strict=True))
        dt = perf_counter()-start
        if cache is not None:
            path = cache / f"{len(data)}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(images=images, seconds=dt), allow_nan=False))
            tmp.replace(path)
        elapsed += dt
        data.update(images)
        if len(data) % 512 == 0:
            logging.info("Predictions %d/%d", len(data), len(paths))
        start = perf_counter()
    if next(batches, None) is not None:
        raise ValueError("Unexpected predictions after the last validation image")
    return data, elapsed, resumed
