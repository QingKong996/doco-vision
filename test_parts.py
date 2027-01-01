from unittest.mock import patch
import unittest

import numpy as np

import calibration
import localization
import parts
import templates


class PartTests(unittest.TestCase):
    def test_object_descriptors_are_symmetric_under_reflection(self):
        rng = np.random.default_rng(331)
        g = rng.random((4, 10, 10, 36), dtype=np.float32)
        b = np.int32([[0, 0, 47, 32], [0, 0, 7, 32], [0, 0, 1, 1], [5, 4, 19, 37]])
        vocab = dict(offset=np.zeros(288), projection=rng.normal(0, .05, (288, 36)),
                     centers=rng.normal(size=(96, 36)), sigma=np.ones((96, 36)),
                     mass=np.full(96, 1/96), bias=np.zeros(96))
        vocab = {k: v.astype(np.float32) for k, v in vocab.items()}
        a = parts.describe(g, b, vocab)
        self.assertEqual(a.shape, (4, parts.DIM))
        np.testing.assert_allclose(parts.describe(parts.mirror(g), b, vocab), a, atol=1e-6)
        np.testing.assert_allclose(parts.describe(g[1:2], b[1:2], vocab), a[1:2], atol=2e-5)
        self.assertTrue(np.isfinite(a).all())

    def test_tables_are_shared_across_grids_of_the_same_image(self):
        image = np.full((300, 200, 3), 80, np.uint8)
        boxes = np.array([[0, 0, 40, 32], [40, 45, 68, 80]])
        cache = {}
        with patch("templates._integral", wraps=templates._integral) as integral:
            templates.grids(image, boxes, cells=8, tables=cache)
            out = templates.grids(image, boxes, tables=cache)
            self.assertEqual(integral.call_count, 1)
        np.testing.assert_array_equal(out, templates.grids(image, boxes))

    def test_compact_candidates_skip_dense_and_adaptive_extraction(self):
        image = np.zeros((22, 24, 3), np.uint8)
        boxes = np.array([[0, 0, 20, 20]])
        zeros = np.zeros((2, 20), np.float32)
        params = dict(compact=True, prior=np.tile([0, .5, -1., 1.], (20, 1)),
                      bias_context=np.zeros(20))
        with (patch("localization.proposals", return_value=boxes),
              patch("localization.contours.proposals", return_value=boxes),
              patch("detector.score_regions", return_value=(zeros, zeros[0], boxes, zeros)) as score,
              patch("templates.score_regions", return_value=zeros),
              patch("multiscale.score", side_effect=AssertionError),
              patch("adaptive.score", side_effect=AssertionError)):
            b, labels, x = localization.candidates(image, params, zeros[0])
            self.assertEqual(score.call_count, 1)
        self.assertEqual(len(labels), 40)
        self.assertEqual(len(x), len(b))
        self.assertTrue(np.isfinite(x).all())

    def test_compact_predictions_map_to_full_resolution(self):
        img = np.zeros((1200, 800, 3), np.uint8)
        with (patch("calibration.read_image", return_value=img),
              patch("localization.locate", return_value=(np.array([[0, 0, 333, 500]]),
                                                         np.array([0]), np.array([.5]))) as locate):
            rows = calibration.detect("unused", {"template_weights": None}, locate)
        self.assertEqual(locate.call_args.args[0].shape, (500, 333, 3))
        self.assertEqual(rows[0]["box"], [0, 0, 800, 1200])
