import unittest

from evaluate import evaluate


class VocEvaluation(unittest.TestCase):
    def test_difficult_duplicate_and_negative(self):
        a, b = (0, 0, 8, 8), (10, 0, 18, 8)
        truth = {"1": [("cat", a, 1), ("cat", b, 0)], "2": [("cat", b, 0)], "3": []}

        def cat(score, box):
            return {"class": "cat", "score": score, "box": box}

        pred = {"1": [cat(.9, a), cat(.7, b), cat(.6, b)],
                "2": [cat(.5, b)], "3": [cat(.8, a)]}
        report = evaluate(truth, pred)
        self.assertEqual(report["classes"]["cat"], dict(positives=2, tp=2, fp=2, ap=.5))
        self.assertEqual(report["mAP"], .5)
        self.assertIsNone(report["classes"]["dog"]["ap"])

    def test_half_recall_and_exact_threshold(self):
        truth = {"1": [("dog", (0, 0, 2, 2), 0)] * 2}
        pred = {"1": [{"class": "dog", "score": .9, "box": (0, 0, 1, 2)}]}
        self.assertAlmostEqual(evaluate(truth, pred)["mAP"], 6 / 11)

    def test_missing_negative_image(self):
        with self.assertRaises(ValueError):
            evaluate({"1": []}, {})

    def test_highest_overlap_difficult_is_ignored(self):
        truth = {"1": [("cat", (0, 0, 6, 6), 0), ("cat", (0, 0, 5, 6), 1)]}
        pred = {"1": [{"class": "cat", "score": .7, "box": (0, 0, 5, 6)}]}
        self.assertEqual(evaluate(truth, pred)["classes"]["cat"],
                         dict(positives=1, tp=0, fp=0, ap=0.))

    def test_invalid_box(self):
        pred = {"1": [{"class": "dog", "score": .3, "box": (4, 0, 4, 1)}]}
        with self.assertRaises(ValueError):
            evaluate({"1": []}, pred)
