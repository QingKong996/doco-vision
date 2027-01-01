import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import Ridge

import calibration
import context
import contours
import multiscale
import templates
from fitting import RidgeFit, fit_splits
from voc import CLASSES


class MultiscaleTests(unittest.TestCase):
    def test_large_image_output_uses_original_pixel_coordinates(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        row = np.array([[25, 0, 500, 281]]), np.array([0]), np.zeros((1, 5))
        with (patch("calibration.read_image", return_value=image),
              patch("calibration.candidates", return_value=row) as candidates,
              patch("calibration.predict_quality", return_value=np.array([.8]))):
            result = calibration.detect("photo.jpg", {"dense_weights": None})
        self.assertEqual(candidates.call_args.args[0].shape, (281, 500, 3))
        self.assertEqual(result[0]["box"], [96, 0, 1920, 1080])

    def test_held_out_and_combined_solutions_use_their_own_examples(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(27, 6)).astype(np.float32)
        y = np.arange(len(x)) % (len(CLASSES)+1)
        w = rng.uniform(.3, 2., size=len(x)).astype(np.float32)
        targets = np.eye(len(CLASSES)+1)[y, :-1]
        chunks = [("held_", iter([(x[:12], y[:12], w[:12], None)])),
                  ("", iter([(x[12:], y[12:], w[12:], None)]))]
        model = fit_splits(RidgeFit(6, 1.2), chunks, 1, "test_")
        for key, n in (("held_test_", 12), ("test_", len(x))):
            reference = Ridge(alpha=1.2, solver="cholesky")
            reference.fit(x[:n], targets[:n], sample_weight=w[:n])
            pred = x @ model[key+"weights"] + model[key+"bias"]
            np.testing.assert_allclose(pred, reference.predict(x), atol=2e-6)

    def test_mining_counts_a_shared_hard_negative_once(self):
        x = np.array([[0.], [1.], [2.]], np.float32)
        neg = np.array([[3.]], np.float16)
        labels = np.array([0, 1, 1])
        batch = (x, labels, np.ones(3), neg)
        model = fit_splits(RidgeFit(1, 1.), [("", iter([batch]))], 1, "test_")
        ref = Ridge(alpha=1.).fit(np.vstack((x, neg)), np.eye(21)[[0, 1, 1, 20], :-1])
        np.testing.assert_allclose(model["test_bias"], ref.intercept_, atol=2e-6)
        np.testing.assert_allclose(model["test_weights"], ref.coef_.T, atol=2e-6)

    def test_dense_pool_and_context_use_the_same_quadrants(self):
        rng = np.random.default_rng(42)
        image = rng.integers(256, size=(81, 107, 3), dtype=np.uint8)
        params = dict(offset=np.zeros(143), projection=rng.normal(size=(143, 6)),
                      centers=rng.normal(size=(4, 6)), sigma=np.ones((4, 6)),
                      mass=np.full(4, .25), bias=np.zeros(4),
                      weights=rng.normal(size=(9*4*13, 3)), intercept=np.zeros(3))
        model = {"scene_"+k: v.astype(np.float32) for k, v in params.items()}
        grid = context.field(image, context.parameters(model))
        np.testing.assert_allclose(context.predict(image, model, grid),
                                   context.predict(image, model), atol=5e-4)

    def test_contour_proposals_and_templates_on_blank_images(self):
        model = {"template_weights": np.zeros((2*templates.DIM+2, 20), np.float32),
                 "template_bias": np.arange(20)}
        for h, w in ((1, 1), (8, 50), (81, 80)):
            image = np.zeros((h, w, 3), np.uint8)
            boxes = contours.proposals(image, limit=31)
            self.assertLessEqual(len(boxes), 31)
            self.assertTrue((boxes[:, 2:] > boxes[:, :2]).all())
            self.assertTrue((boxes[:, :2] >= 0).all())
            self.assertTrue((boxes[:, 2:] <= [w, h]).all())
            scores = templates.score_regions(image, boxes, model)
            self.assertEqual(scores.shape, (len(boxes), 20))
            self.assertTrue((scores == model["template_bias"]).all())

    def test_scale_quota_retains_weaker_small_object(self):
        boxes = np.array([[0, 0, 2, 2]] + [[5+9*i, 5, 13+9*i, 13] for i in range(6)])
        area = np.array([.01] + [.15]*6)
        score = np.ones((len(boxes), len(CLASSES)))
        score[0] *= .05
        labels, ids, ranks = multiscale.shortlist(
            boxes, score, score, score, area, np.zeros((len(boxes), 2)), np.zeros_like(score))
        self.assertEqual(set(labels[ids == 0]), set(range(len(CLASSES))))
        self.assertTrue((ranks[ids == 0] > 0).all())
