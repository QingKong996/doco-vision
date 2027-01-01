import unittest
from unittest.mock import patch

import numpy as np

import localization
import verification
from voc import CLASSES


class VerificationTests(unittest.TestCase):
    def test_screen_keeps_distinct_scales_and_preserves_source_order(self):
        wh = np.array([200, 200])
        sizes = np.repeat([10, 40, 70, 110], 120)
        boxes = np.column_stack((np.zeros((len(sizes), 2)), sizes, sizes)).astype(np.int32)
        scores = np.ones((len(boxes), len(CLASSES)), np.float32)
        prior = np.tile([0., 1., -1., 1.], (20, 1))
        ids = localization.prescreen(boxes, wh, scores, scores[0], prior, 100)
        self.assertTrue((np.diff(ids) > 0).all())
        self.assertEqual(np.bincount(ids//120).tolist(), [17, 23, 28, 32])

    def test_fast_path_relies_on_parts_and_templates(self):
        image = np.full((30, 50, 3), 150, np.uint8)
        boxes = np.array([[0, 0, 8, 12], [5, 6, 44, 21]], np.int32)
        scene = np.full(20, .05, np.float32)
        params = dict(fast=True, prior=np.tile([0, 1., -1., 1.], (20, 1)), bias_context=scene)
        z = np.zeros((4, 20), np.float32)
        with (patch("localization.proposals", return_value=boxes),
              patch("localization.contours.proposals", return_value=boxes),
              patch("detector.score_regions", side_effect=AssertionError),
              patch("adaptive.score", side_effect=AssertionError),
              patch("templates.score_regions", return_value=z),
              patch("parts.scores", return_value=z)):
            b, labels, x = localization.candidates(image, params, scene)
        self.assertEqual((len(b), len(labels)), (80, 80))
        self.assertTrue(np.isfinite(x).all())

    def test_reflected_projection_matches_explicit_descriptor_reordering(self):
        rng = np.random.default_rng(5)
        data = tuple(rng.standard_normal((8, k)) for k in [128, 128, 12, 4])
        m = dict(g=np.zeros(4), std=np.ones(4))
        for v, key, width in zip(data, "abc", [48, 24, 12]):
            m[key] = v.mean(0)
            m["p"+key] = rng.normal(0, .01, (v.shape[1], width))
        a, b, c, g = data
        flip = (a[:, verification.MIRROR], b[:, verification.MIRROR], c[:, verification.COLOR], g)
        np.testing.assert_allclose(verification.project(data, m, True), verification.project(flip, m), atol=1e-6)

    def test_shared_windows_are_encoded_once_in_input_order(self):
        boxes = np.array([[2, 1, 3, 4], [1, 2, 4, 5], [2, 1, 3, 4]])
        params = dict(mean=np.zeros(2), weights=np.eye(2), rate=np.ones(2))
        with patch("verification.describe", side_effect=lambda frame, b, model, scales: b[:2]) as encode:
            scores = verification.classify(None, boxes, params, (10,))
        self.assertEqual(encode.call_count, 2)
        np.testing.assert_array_equal(scores.argmax(1), [0, 1, 0])
        np.testing.assert_array_equal(scores[0], scores[2])

    def test_ridge_uses_only_present_classes(self):
        x = np.eye(6, dtype=np.float32)
        y = np.array([0, 1, 0, 0, 1, 1])
        p = verification.solve(x, y, x.mean(0), 1)
        self.assertEqual(p["rate"].tolist(), [.5, .5]+[0.]*18)
        np.testing.assert_array_equal((x @ p["weights"]).argmax(1), y)

    def test_verification_scores_only_the_top_candidates(self):
        scores = np.array([.2, .75, .8])
        labels = np.array([4, 3, 0])
        boxes = np.arange(12).reshape(3, 4)
        values = np.zeros((2, 20), np.float32)
        values[0, 2] = values[1, 3] = 3.
        with patch("verification.classify", return_value=values) as classifier:
            out = verification.rescore(None, boxes, labels, scores, {"fast": True}, 2)
        np.testing.assert_array_equal(classifier.call_args.args[1], boxes[[2, 1]])
        self.assertEqual(classifier.call_args.args[-1], (10, 20, 40))
        self.assertEqual(out[0], scores[0])
        self.assertGreater(out[1], scores[1])
        self.assertLess(out[2], scores[2])
        self.assertTrue(((out >= 0) & (out <= 1)).all())
