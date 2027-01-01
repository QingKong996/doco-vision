import unittest
from unittest.mock import patch

import numpy as np

import context
import views
from voc import CLASSES


class ViewTests(unittest.TestCase):
    def test_views_have_bounded_extents_and_one_full_frame(self):
        for w, h in ((500, 375), (317, 456), (1, 1)):
            for count in (1, 6, 11):
                crops = list(views.tiles(w, h, count))
                self.assertEqual(len(crops), count)
                self.assertEqual(crops[0], (0, 0, w, h, False))
                self.assertEqual(sum(c[-1] for c in crops), int(count > 1))
                self.assertTrue(all(0 <= x < r <= w and 0 <= y < b <= h for x, y, r, b, _ in crops))

    def test_projecting_boxes_distinguishes_real_and_artificial_edges(self):
        boxes = np.array([[0, 0, 7, 5], [1, 2, 6, 8]])
        wh = np.array([20, 10])
        b, d = views.project(boxes, (0, 0, 20, 10, True), wh)
        np.testing.assert_array_equal(b, [[13, 0, 20, 5], [14, 2, 19, 8]])
        np.testing.assert_array_equal(d, [1., 1.])
        b, d = views.project(boxes, (10, 0, 20, 10, False), wh)
        np.testing.assert_array_equal(b, [[10, 0, 17, 5], [11, 2, 16, 8]])
        np.testing.assert_allclose(d, [0., .2])

    def test_crop_evidence_can_recover_a_class_missing_from_the_initial_labels(self):
        b = np.array([[6, 4, 56, 20]])
        c = np.array([CLASSES.index("cat")])
        dog = CLASSES.index("dog")
        s, v, depth = np.array([.4]), np.array([0]), np.ones(1)
        wh = np.array([80, 40])
        boxes, idx, strength, vote = views.select(b, c, s, v, depth, wh, 12)
        np.testing.assert_array_equal(boxes, b)
        raw = np.zeros((1, len(CLASSES)))
        raw[0, dog] = 4.
        scene = np.zeros(len(CLASSES)+(len(CLASSES)+1)*32)
        scene[dog] = .95
        crops = dict(raw=raw, rate=np.full(len(CLASSES), .05), boxes=boxes, aligned=boxes,
                     quality=s, q1=s, q2=s)
        x, rects, labels, p = views.match(b, c, s, v, depth, wh, idx, strength, vote, crops, scene)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual(labels[0], c[0])
        self.assertEqual(labels[p.argmax()], dog)
        np.testing.assert_array_equal(rects, np.repeat(b, 3, axis=0))

    def test_targets_exclude_difficult_and_keep_one_best_match(self):
        b = np.array([[0, 0, 20, 10], [1, 0, 20, 10], [40, 0, 50, 20]])
        gt = [(CLASSES[0], b[0], False), (CLASSES[0], b[2], True)]
        y, valid, delta = views.targets(b, np.zeros(3, int), np.array([.4, .9, .7]), gt)
        np.testing.assert_array_equal(valid, [True, True, False])
        np.testing.assert_array_equal(y[:2, 0], [0, 1])
        np.testing.assert_array_equal(delta[0], np.zeros(4))
        self.assertTrue(np.isfinite(delta).all())

    def test_tied_scores_are_suppressed_in_stable_order(self):
        b = np.array([[0, 0, 50, 50]]*3)
        result = views.suppress(b, np.array([1, 1, 3]), np.ones(3))
        self.assertEqual(result[0], 1.)
        self.assertLess(result[1], result[2])
        self.assertLess(result[2], 1.)

    def test_held_scene_projection_uses_no_labels_from_held_images(self):
        rng = np.random.default_rng(9)
        x = rng.standard_normal((12, 9, 4)).astype(np.float16)
        y = rng.integers(0, 2, (12, len(CLASSES)))
        with patch("context.feature_batches", side_effect=lambda *_a, **_kw: zip(x, y)):
            a, first = context.fit(range(12), 4, 1, {}, paired=True)
            y[:4] = 1-y[:4]
            b, second = context.fit(range(12), 4, 1, {}, paired=True)
        held = x[:4].reshape(4, -1).astype(np.float32) @ a["held_scene_weights"]+a["held_scene_intercept"]
        np.testing.assert_allclose(first, held, atol=1.e-5)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(a["held_scene_weights"], b["held_scene_weights"])
        self.assertFalse(np.array_equal(a["scene_weights"], b["scene_weights"]))
