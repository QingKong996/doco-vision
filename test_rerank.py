import unittest
from unittest.mock import patch

import numpy as np

import localization
import rerank
import verification
from voc import CLASSES


class RerankingTests(unittest.TestCase):
    def test_positive_target_uses_only_the_best_candidate_per_object(self):
        a, b, d = (0, 0, 20, 20), (40, 0, 60, 20), (0, 30, 12, 45)
        boxes = np.array([a, (1, 1, 20, 20), b, d, b])
        labels = np.array([0, 0, 0, 0, 1])
        rows = [(CLASSES[0], a, 0), (CLASSES[0], b, 0), (CLASSES[0], d, 1)]
        y, valid = rerank.targets(boxes, labels, np.array([.6, .7, .4, .5, .8]), rows)
        np.testing.assert_array_equal(valid, [1, 1, 1, 0, 1])
        np.testing.assert_array_equal(y[valid, 0], [0, 1, 1, 0])
        self.assertEqual(y[0, 2], 1.)

    def test_shortlist_retains_a_distant_candidate(self):
        boxes = np.int32([[1, 1, 15, 15], [2, 2, 16, 15], [40, 40, 60, 60]])
        scores = np.array([.88, .78, .65])
        labels = np.zeros(3, int)
        np.testing.assert_array_equal(rerank.shortlist(boxes, labels, scores, 2), [0, 2])
        adjusted = rerank.suppress(boxes, labels, scores)
        np.testing.assert_array_equal(adjusted[[0, 2]], scores[[0, 2]])
        self.assertLess(adjusted[1], scores[1])

    def test_crop_fit_excludes_2007_labels_from_the_partial_solution(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(14, 8)).astype(np.float32)
        y = np.arange(14) % 5
        mean = x[:9].mean(0)
        ref = verification.solve(x[:9].copy(), y[:9], mean, 1)
        model = verification.solve(x.copy(), y, mean, 1, 9)
        for k in ref:
            np.testing.assert_allclose(model["held_"+k], ref[k], atol=2e-6)

    def test_training_windows_use_a_ranker_fitted_on_other_images(self):
        paths = list(range(15))
        with (patch("localization.features", return_value=iter(paths)),
              patch("localization.solve", side_effect=lambda rows, _: {"seen": set(rows)})):
            result = localization.fit(paths, paths, {}, 1, cross_fit=True)
        self.assertEqual(result["seen"], set(paths))
        for i, fold in enumerate(result["held_folds"]):
            seen = result[f"held_fold{fold}_seen"]
            self.assertNotIn(i, seen)
            self.assertEqual(seen, set(np.flatnonzero(result["held_folds"] != fold)))

    def test_crop_scores_are_scattered_back_to_the_correct_rows(self):
        boxes = np.array([[0, 0, 10, 10], [3, 3, 12, 12], [40, 40, 60, 60]])
        cls = np.array([0, 1, 2])
        scores = np.array([.75, .6, .82])
        ids = np.array([2, 0])
        rate = np.ones(20, np.float32)/20
        crops = np.zeros((2, 20), np.float32)
        crops[0, 2] = crops[1, 2] = 2.
        x, prob = rerank.evidence(boxes, cls, scores, scores[:, None], ids, crops, rate)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[:, -2], [1, 0, 1])
        self.assertLess(prob[0], scores[0])
        self.assertEqual(prob[1], scores[1])
        self.assertGreater(prob[2], scores[2])
