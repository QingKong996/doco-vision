from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from calibration import pack, predict_quality, training_rows
from context import patches, solve
from doco import checkpoint
from voc import CLASSES


class CalibrationTests(unittest.TestCase):
    def test_numeric_forest_matches_sklearn(self):
        rng = np.random.default_rng(42)
        x = rng.random((170, 8), dtype=np.float32)
        forest = ExtraTreesRegressor(n_estimators=7, max_depth=6, random_state=42)
        forest.fit(x[:100], x[:100, 2] - x[:100, 3]**2)
        model = pack(forest)
        for rows in (x[100:], x[100:101]):
            np.testing.assert_allclose(predict_quality(rows, model), forest.predict(rows), atol=1e-7)

    def test_quadrants_and_flat_input(self):
        x, bins = patches(np.zeros((12, 5, 3), np.uint8))
        self.assertEqual(x.shape, (len(bins), 143))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(set(bins), {0, 1, 2, 3})

    def test_ignore_difficult_boxes_and_keep_background(self):
        boxes = np.array([[0, 0, 5, 5], [6, 0, 11, 5], [0, 10, 5, 15]])
        descriptors = np.arange(6).reshape(3, 2)
        rows = [("cat", boxes[0], 1), ("cat", boxes[1], 0)]
        with (patch("calibration.read_image"), patch("calibration.objects", return_value=rows),
              patch("calibration.candidates", return_value=(boxes, np.full(3, CLASSES.index("cat")), descriptors))):
            x, y = training_rows(("photo.jpg", None), {})
        np.testing.assert_array_equal(x, descriptors[1:])
        np.testing.assert_allclose(y, [1., 0.])

    def test_training_only_context_solve_with_neutral_difficult_targets(self):
        x = np.array([[1, 0], [3, 2], [4, 3]], np.float32)
        y = np.array([[1, 0], [-1, 1], [0, 1]])
        gram = x @ x.T
        weights, rate = solve(np.tril(gram).copy(order="F"), y, workers=1)
        np.testing.assert_allclose(rate, [.5, 2/3])
        target = np.where(y < 0, 0., y-rate)
        expected = np.linalg.solve(gram + .6*np.eye(3), target)
        np.testing.assert_allclose(weights, expected, atol=1e-6)

    def test_checkpoint_resumes_only_completed_stages(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "regions.npz"
            path.with_suffix(".tmp").write_bytes(b"interrupted")
            result = checkpoint(path, lambda: {"weights": np.arange(5)})
            loaded = checkpoint(path, lambda: self.fail("Repeated a completed fit"))
            np.testing.assert_array_equal(result["weights"], loaded["weights"])
            self.assertFalse(path.with_suffix(".tmp").exists())
