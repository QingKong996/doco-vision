from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

import adaptive
from calibration import pack, predict_quality
from checkpoints import checkpoint, features
from fitting import RidgeFit
from localization import adjust, shortlist, targets
from voc import CLASSES


class LocalizationTests(unittest.TestCase):
    def test_cache_recovers_numeric_batches_and_missing_values(self):
        calls = []

        def extract(i):
            calls.append(i)
            return (np.arange(i), None) if i % 2 else None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = list(features(extract, range(139), 1, root))
            (root / "128.npz").write_bytes(b"interrupted")
            calls.clear()
            resumed = list(features(extract, range(139), 1, root))
            self.assertEqual(calls, list(range(128, 139)))
            self.assertIsNone(resumed[0])
            self.assertIsNone(resumed[1][1])
            for i in range(1, 139, 2):
                np.testing.assert_array_equal(original[i][0], resumed[i][0])
            path = root / "model.npz"
            path.write_bytes(b"")
            saved = checkpoint(path, lambda: {"w": np.arange(3)})
            np.testing.assert_array_equal(saved["w"], np.arange(3))

    def test_memberships_and_relative_coordinates(self):
        grids = np.float32([[2, 3, 5, 5], [0, 0, 1, 1], [3, 2, 7, 4]])
        rows, patches, u, v, scale = adaptive.memberships(grids, 7, 6)
        np.testing.assert_array_equal(rows, [0]*8 + [2]*9)
        np.testing.assert_array_equal(patches[:8], [8, 10, 12, 14, 16, 18, 20, 22])
        np.testing.assert_allclose(u[:3], [-1., -1/3, 1/3], atol=1e-6)
        np.testing.assert_allclose(v[:8], [-1.]*4 + [0.]*4)
        np.testing.assert_allclose(scale[:6], np.log(np.sqrt(6)/13), atol=1e-6)

    def test_adaptive_features_use_only_the_corresponding_boxes(self):
        rng = np.random.default_rng(23)
        image = rng.integers(256, size=(50, 90, 3), dtype=np.uint8)
        params = dict(offset=np.zeros(144), projection=rng.normal(size=(144, 48)),
                      centers=rng.normal(size=(128, 48)), sigma=np.ones((128, 48)),
                      mass=np.full(128, 1/128), bias=np.zeros(128))
        params = {k: v.astype(np.float32) for k, v in params.items()}
        boxes = np.array([[0, 0, 90, 50], [30, 23, 45, 32], [0, 1, 1, 2]])
        matrix = adaptive.features(image, boxes, params)
        self.assertTrue(np.isfinite(matrix).all())
        self.assertEqual(matrix.shape, (3, 13440))
        for i in range(2):
            single = adaptive.features(image, boxes[i:i+1], params)
            np.testing.assert_allclose(matrix[i], single[0], atol=2e-5)

    def test_window_batches_preserve_input_order_and_scores(self):
        rng = np.random.default_rng(17)
        image = rng.integers(256, size=(64, 96, 3), dtype=np.uint8)
        params = dict(offset=np.zeros(144), projection=rng.normal(0, .08, (144, 48)),
                      centers=rng.normal(size=(128, 48)), sigma=np.ones((128, 48)),
                      mass=np.full(128, 1/128), bias=np.zeros(128))
        params = {k: v.astype(np.float32) for k, v in params.items()}
        model = {"adaptive_" + k: v for k, v in params.items()}
        w = rng.normal(0, .2, (13440, len(CLASSES))).astype(np.float32)
        bias = rng.random(len(CLASSES), dtype=np.float32)
        model.update(adaptive_weights=w, adaptive_intercept=bias)
        boxes = np.array([[0, 0, 96, 64], [25, 12, 41, 23], [12, 8, 56, 43]])
        ids = rng.permutation(np.repeat(np.arange(len(boxes)), 123))
        ref = np.vstack([adaptive.features(image, b[None], params)[0] for b in boxes])
        result = adaptive.score(image, boxes[ids], model)
        np.testing.assert_allclose(result, (ref @ w + bias)[ids], atol=2e-5)

    def test_ridge_quality_target_and_diagonal_regularizer(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(40, 6)).astype(np.float32)
        y = np.arange(40) % 21
        weights = rng.uniform(.2, 2., len(x)).astype(np.float32)
        q = rng.uniform(.65, 1., len(x)).astype(np.float32)
        penalty = np.arange(1, 7)
        fit = RidgeFit(6, 2.)
        fit.add(x, y, weights, q)
        coef, bias = fit.solve(penalty)
        z = x/np.sqrt(penalty)
        ref = Ridge(alpha=1.).fit(z, np.eye(21)[y, :-1]*q[:, None], sample_weight=weights)
        np.testing.assert_allclose(x @ coef + bias, ref.predict(z), atol=2e-6)

    def test_multi_output_forest_and_clipped_offset(self):
        x = np.random.default_rng(5).random((100, 8), dtype=np.float32)
        model = ExtraTreesRegressor(n_estimators=8, max_depth=8, random_state=0)
        model.fit(x[:80], x[:80, 4:])
        np.testing.assert_allclose(predict_quality(x[80:], pack(model)),
                                   model.predict(x[80:]), atol=1e-7)
        boxes = np.array([[5, 10, 25, 40], [0, 0, 1, 1]])
        wh = np.array([25, 40])
        np.testing.assert_array_equal(adjust(boxes, np.zeros((2, 4)), wh), boxes)
        moved = adjust(boxes, np.array([[1., 1., 1., 1.], [-1., -1., -1., -1.]]), wh)
        self.assertTrue((moved[:, 2:] > moved[:, :2]).all())
        self.assertTrue((moved[:, :2] >= 0).all() and (moved[:, 2:] <= wh).all())

    def test_positive_negative_and_difficult_windows(self):
        boxes = np.array([[0, 0, 5, 5], [0, 0, 6, 5], [10, 0, 15, 5], [6, 8, 10, 12]])
        labels = np.full(len(boxes), CLASSES.index("car"))
        y, valid, matched = targets(boxes, labels, [("car", boxes[0], 0), ("car", boxes[2], 1)])
        np.testing.assert_allclose(y, [1., 5/6, 0., 0.])
        np.testing.assert_array_equal(valid, [True, True, False, True])
        np.testing.assert_array_equal(matched[1], boxes[0])
        lab, idx, _ = shortlist(np.ones((4, 20)), np.ones(4))
        self.assertEqual(len(lab), 80)
        self.assertEqual(len(np.unique(idx)), 4)
