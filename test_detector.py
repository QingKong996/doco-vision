import tempfile
import unittest
from pathlib import Path

import numpy as np

from detector import discount_nested, region_scores
from fisher import GRID, pool_boxes
from refine import correct
from regions import proposals
from voc import objects


class DetectionTests(unittest.TestCase):
    def test_voc_pixel_coordinates(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "Annotations").mkdir()
            (root / "Annotations/example.xml").write_text(
                "<annotation><object><name>bird</name><difficult>1</difficult>"
                "<bndbox><xmin>1</xmin><ymin>3</ymin><xmax>7</xmax><ymax>3</ymax>"
                "</bndbox></object></annotation>"
            )
            rows = list(objects(root / "JPEGImages/example.jpg"))
        self.assertEqual(rows, [("bird", (0, 2, 7, 3), 1)])

    def test_proposals_in_bounds(self):
        for h, w in ((1, 1), (72, 100), (300, 80)):
            boxes = proposals(np.zeros((h, w, 3), np.uint8))
            self.assertGreater(len(boxes), 0)
            self.assertTrue((boxes[:, :2] >= 0).all())
            self.assertTrue((boxes[:, :2] < boxes[:, 2:]).all())
            self.assertTrue((boxes[:, 2:] <= [w, h]).all())

    def test_chunked_scores_match_concatenation(self):
        rng = np.random.default_rng(42)
        field = rng.normal(size=(GRID+1, GRID+1, 8)).astype(np.float32)
        xy = np.hstack((rng.random((113, 2))*.4, .6+rng.random((113, 2))*.4))
        hog = rng.normal(size=(len(xy), 5)).astype(np.float32)
        weights = rng.normal(size=(13, 20)).astype(np.float32)
        direct = np.hstack((pool_boxes(field, xy), hog)) @ weights
        np.testing.assert_allclose(region_scores(field, xy, hog, weights), direct, atol=2e-6)

    def test_refinement_clips_at_image_boundary(self):
        boxes = np.array([[0, 0, 50, 100]])
        xy = boxes / [50, 100, 50, 100]
        weights = np.zeros((1, 16, 4))
        weights[0, -1, 2:] = 2
        result = correct(boxes, [0], [0], xy, np.zeros((1, 1)), weights, np.array([50, 100]))
        np.testing.assert_array_equal(result, boxes)

    def test_only_discount_nested_boxes_of_same_class(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 4, 4], [1, 1, 4, 4], [11, 1, 14, 4]])
        scores = discount_nested(boxes, np.array([1, 1, 2, 1]), np.array([.9, .8, .7, .6]))
        np.testing.assert_allclose(scores, [.9, .36, .7, .6])
