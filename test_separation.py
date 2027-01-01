import unittest

import numpy as np

from separation import divide, expand, targets


class SeparationTests(unittest.TestCase):
    def test_two_distinct_objects_explain_a_wide_window(self):
        boxes = np.array([[0, 0, 60, 40], [80, 0, 140, 40]])
        parent = np.array([[0, 0, 140, 40]])
        pair = targets(parent, np.array([3]), boxes, np.array([3, 3]))[0]
        np.testing.assert_array_equal(pair[1:], [0, 1, 0, 1, 1])
        vertical = targets(parent[:, [1, 0, 3, 2]], np.array([3]),
                           boxes[:, [1, 0, 3, 2]], np.array([3, 3]))[0]
        np.testing.assert_array_equal(vertical[1:], [0, 0, 1, 1, 1])

    def test_other_classes_and_overlapping_duplicates_do_not_form_pairs(self):
        boxes = np.array([[0, 0, 40, 40], [2, 0, 42, 40], [60, 0, 100, 40]])
        y = targets(np.array([[0, 0, 100, 40]]), np.array([1]), boxes, np.array([1, 1, 2]))
        np.testing.assert_array_equal(y[0, 2:], np.zeros(4))

    def test_children_stay_inside_the_image(self):
        boxes = np.array([[0, 0, 1, 1], [2, 0, 100, 50]])
        parts = divide(boxes, np.array([100, 50]))
        self.assertEqual(parts.shape, (2, 4, 4))
        self.assertTrue((parts[:, :, 2:] > parts[:, :, :2]).all())
        self.assertTrue((parts >= 0).all() and (parts <= [100, 50, 100, 50]).all())

    def test_suppression_only_compares_new_boxes(self):
        boxes = np.array([[0, 0, 100, 60], [1, 0, 99, 60]])
        rects = divide(boxes[:1], np.array([100, 60])).reshape(1, 2, 2, 4)
        scores = np.array([.9, .5])
        b, c, p = expand(boxes, np.array([3, 3]), scores, rects, rects, np.zeros((1, 6)))
        np.testing.assert_array_equal(p, [.9, .5, 0., 0.])
        np.testing.assert_array_equal(c, [3]*4)
        np.testing.assert_array_equal(b[2:], rects[0, 0])
        np.testing.assert_array_equal(scores, [.9, .5])
