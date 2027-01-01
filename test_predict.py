import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from detector import detect
from fisher import ImageError, read_image
from predict import Predictor


class PredictionTests(unittest.TestCase):
    def test_mirror_uses_half_open_boxes_and_averages_scores(self):
        image = np.zeros((10, 20, 3), np.uint8)
        boxes = np.array([[2, 1, 12, 9]])
        local = np.ones((1, 1))
        context = np.ones(1)
        model = dict(prior=np.array([[np.log(1.25), 1, np.log(.4), 1]]), mirror=True)
        with (patch("detector.read_image", return_value=image),
              patch("detector.proposals", return_value=boxes),
              patch("detector.score_regions") as score, patch("detector.select") as select):
            score.side_effect = [(local, context, None, None), (local*3, context*2, None, None)]
            detect("photo.jpg", model)
        np.testing.assert_array_equal(score.call_args.args[1], [[8, 1, 18, 9]])
        expected = 2.05 * 1.62**.75 * np.exp(-.55 * .3**2) * .4**.075
        np.testing.assert_allclose(select.call_args.args[2], [[expected]])

    def test_batch_reports_bad_images_and_filters_without_reloading(self):
        rows = [{"class": "car", "score": s, "box": [2, 1, 12, 9]} for s in (.5, .25, .1)]
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            source = base / "photo.png"
            cv2.imwrite(str(source), np.zeros((20, 40, 3), np.uint8))
            invalid = base / "empty.png"
            invalid.touch()
            with patch("predict.load_model", return_value={"threshold": .25}) as load:
                detector = Predictor(base)
                with patch("doco.detect", return_value=rows):
                    self.assertEqual(detector(source)["detections"], rows[:2])
                    first = next(detector.batch([source], preview_dir=base / "out"))
                    self.assertTrue(Path(first["preview"]).is_file())
                    self.assertFalse(cv2.imread(str(source)).any())
                self.assertIn("error", detector(invalid))
                load.assert_called_once()

    def test_array_input_uses_the_same_threshold_without_file_io(self):
        image = np.zeros((11, 13, 3), np.uint8)[:, ::-1]
        image[5, 7] = [12, 80, 249]
        original = image.copy()
        rows = [{"class": "bird", "score": s, "box": [5, 2, 9, 10]} for s in (.8, .5, .23)]
        with (patch("predict.load_model", return_value={"threshold": .5}),
              patch("predict.detect", return_value=rows) as run,
              patch("fisher.cv2.imread", side_effect=AssertionError)):
            self.assertEqual(Predictor("run").predict_image(image), rows[:2])
            bgr = read_image(run.call_args.args[0])
        self.assertTrue(bgr.flags.c_contiguous)
        np.testing.assert_array_equal(bgr, original)
        np.testing.assert_array_equal(image, original)

    def test_invalid_arrays_fail_before_feature_extraction(self):
        for image in (np.zeros((0, 4, 3), np.uint8), np.zeros((20, 20), np.uint8),
                      np.zeros((3, 4, 4), np.uint8), np.zeros((4, 4, 3), np.float32)):
            with self.subTest(shape=image.shape, dtype=image.dtype), self.assertRaisesRegex(ImageError, "BGR"):
                read_image(image)

    def test_invalid_parameters(self):
        with patch("predict.load_model", return_value={}):
            with self.assertRaises(ValueError):
                Predictor("run", min_score=np.nan)
            with self.assertRaises(ValueError):
                Predictor("run", limit=0)
            with self.assertRaises(ValueError):
                list(Predictor("run").batch([], workers=0))
