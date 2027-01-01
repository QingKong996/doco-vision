from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import alignment
import layout
from fisher import GRID, pool_boxes, pooled_scores
from voc import CLASSES


class AlignmentTests(unittest.TestCase):
    def test_pooled_scores_match_independent_windows(self):
        rng = np.random.default_rng(32)
        field = rng.normal(size=(GRID+1, GRID+1, 320)).astype(np.float32)
        weights = rng.normal(size=(320, 20)).astype(np.float32)
        boxes = rng.uniform(0., .65, (155, 2))
        xy = np.vstack((np.hstack((boxes, boxes+.3)), [[0., 0., 1., 1.]]*3))
        expected = pool_boxes(field, xy) @ weights
        np.testing.assert_allclose(pooled_scores(field, xy, weights), expected, atol=3e-6)

    def test_layout_encodes_occupancy_and_ignores_difficult_positives(self):
        rows = [("cat", [0, 0, 90, 60], 0), ("dog", [5, 10, 75, 55], 1)]
        with (patch("layout.objects", return_value=rows), patch("layout.ET.parse") as xml):
            xml.return_value.findtext.side_effect = ["90", "60"]
            result = layout.targets(Path("JPEGImages/x.jpg"))
        cat, dog = (CLASSES.index(c) for c in ("cat", "dog"))
        self.assertEqual(result[dog, 0], -1.)
        np.testing.assert_allclose(result[cat, 3:12], np.ones(9))
        np.testing.assert_allclose(result[-1], result[cat])

    def test_layout_projection_keeps_the_class_prefix(self):
        rng = np.random.default_rng(51)
        x = rng.random((12, 21, 32), dtype=np.float32)
        z, params = layout.compress(x)
        self.assertLessEqual(z.shape[1], len(x))
        labels = rng.normal(size=(12, 20)).astype(np.float32)
        expanded = layout.expand(np.hstack((labels, z)), params)
        np.testing.assert_allclose(expanded[:, :20], labels)
        np.testing.assert_allclose(expanded[:, 20:], x.reshape(12, -1), atol=5e-6)

    def test_reflection_changes_the_sign_of_horizontal_offsets_only(self):
        rng = np.random.default_rng(31)
        image = rng.integers(255, size=(80, 84, 3), dtype=np.uint8)
        boxes = np.array([[18, 15, 50, 47], [30, 36, 62, 60]])
        a, b = alignment.describe(image, boxes)
        reflected = boxes.copy()
        reflected[:, [0, 2]] = image.shape[1]-boxes[:, [2, 0]]
        c, d = alignment.describe(image[:, ::-1].copy(), reflected)
        np.testing.assert_allclose(c, a, atol=.0002)
        np.testing.assert_allclose(d, -b, atol=.0002)

    def test_post_alignment_suppresses_only_overlapping_same_class(self):
        image = np.zeros((60, 90, 3), np.uint8)
        boxes = np.array([[10, 5, 55, 51]]*3)
        labels = np.array([3, 3, 6])
        scores = np.array([.8, .7, .6])
        with patch("alignment.move", return_value=(boxes, np.full(3, .6))):
            moved, ranked = alignment.correct(image, boxes, labels, scores, {})
        np.testing.assert_array_equal(moved, boxes)
        self.assertLess(ranked[1], ranked[2])
        odds = ranked/(1.-ranked)
        self.assertAlmostEqual(odds[0]/odds[2], (.8/.2)/(.6/.4))

    def test_strong_alignment_cannot_push_scores_above_one(self):
        image = np.zeros((100, 100, 3), np.uint8)
        boxes = np.array([[1, 1, 5, 5], [20, 20, 24, 24]])
        labels, scores = np.array([1, 1]), np.array([.93, .95])
        with patch("alignment.move", return_value=(boxes, np.ones(2))):
            _, ranked = alignment.correct(image, boxes, labels, scores, {})
        self.assertTrue((ranked > scores).all())
        self.assertTrue((ranked < 1.).all())
        self.assertLess(ranked[0], ranked[1])
