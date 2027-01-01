from pathlib import Path
import tempfile
import unittest

from checkpoints import fingerprint, score
from workers import map_images


class ResumeTests(unittest.TestCase):
    def test_validation_continues_from_a_complete_batch(self):
        paths = [Path(f"{i:06}.jpg") for i in range(271)]
        called = []

        def predict(batch):
            for path in batch:
                called.append(path)
                if len(called) == 150:
                    raise InterruptedError
                yield [{"id": path.stem}]

        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            with self.assertRaises(InterruptedError):
                score(paths, predict, cache)
            (cache / "128.json").write_bytes(b"truncated")
            called.clear()
            rows, elapsed, resumed = score(paths, predict, cache)
            self.assertEqual(resumed, 128)
            self.assertEqual(called, paths[128:])
            self.assertEqual(rows, {p.stem: [{"id": p.stem}] for p in paths})
            called.clear()
            cached, total, count = score(paths, predict, cache)
            self.assertEqual((cached, total, count), (rows, elapsed, len(paths)))
            self.assertEqual(called, [])

    def test_validation_keys_separate_models_and_inputs_without_annotations(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / f"{i}.jpg" for i in range(2)]
            for p in paths:
                p.touch()
            model = Path(temp) / "model.npz"
            model.write_bytes(b"first")
            key = fingerprint(paths, model=model)
            self.assertNotEqual(key, fingerprint(paths[::-1], model=model))
            model.write_bytes(b"second")
            self.assertNotEqual(key, fingerprint(paths, model=model))

    def test_slow_consumer_bounds_prefetch_and_preserves_order(self):
        consumed = []

        def stream():
            for i in range(137):
                consumed.append(i)
                yield -i

        results = map_images(abs, stream(), 2)
        self.assertEqual(next(results), 0)
        self.assertLessEqual(len(consumed), 24)
        self.assertEqual(list(results), list(range(1, 137)))
