"""Single-model inference over raw image paths with JSON Lines output."""

import argparse
import json
import logging
from pathlib import Path
import sys

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from doco import detect, load_model, predict_many
from fisher import read_image
from voc import CLASSES


def preview(image, detections, target):
    canvas = image.copy()
    for row in reversed(detections):
        x, y, right, bottom = row["box"]
        hue = CLASSES.index(row["class"]) * 37 % 180
        color = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.rectangle(canvas, (x, y), (right-1, bottom-1), color, 2)
        label = f"{row['class']} {row['score']:.2f}"
        point = (x, max(y-4, 14))
        for ink, width in [((0, 0, 0), 3), (color, 1)]:
            cv2.putText(canvas, label, point, cv2.FONT_HERSHEY_SIMPLEX, .5, ink, width, cv2.LINE_AA)
    if not cv2.imwrite(str(target), canvas):
        raise OSError(f"Cannot write {target}")


class Predictor:
    def __init__(self, model, *, min_score=None, limit=20):
        self.model = load_model(model)
        if min_score is None:
            min_score = float(self.model.get("threshold", .1))
        if not np.isfinite(min_score) or limit < 1:
            raise ValueError("Use a finite score cutoff and a positive detection limit")
        self.min_score = min_score
        self.limit = limit

    def _filter(self, rows):
        return [r for r in rows if r["score"] >= self.min_score][:self.limit]

    def predict_image(self, image):
        """Return detections on an OpenCV BGR frame in its original pixel coordinates."""
        with threadpool_limits(limits=1, user_api="blas"):
            return self._filter(detect(image, self.model))

    def batch(self, images, *, workers=1, preview_dir=None):
        if workers < 1:
            raise ValueError("workers must be positive")
        paths = [Path(path) for path in images]
        if not paths:
            return
        if preview_dir is not None:
            preview_dir = Path(preview_dir)
            preview_dir.mkdir(parents=True, exist_ok=True)
        predictions = predict_many(paths, self.model, min(len(paths), workers), tolerant=True)
        for i, (path, rows) in enumerate(zip(paths, predictions, strict=True)):
            if rows is None:
                yield {"image": str(path), "error": "Cannot read image", "detections": []}
                continue
            detections = self._filter(rows)
            result = {"image": str(path), "detections": detections}
            if preview_dir is not None:
                target = preview_dir / f"{i:05d}_{path.stem}_doco.jpg"
                image = read_image(path, ignore_orientation="local" in self.model or "quality" in self.model)
                preview(image, detections, target)
                result["preview"] = str(target)
            yield result

    def __call__(self, path):
        with threadpool_limits(limits=1, user_api="blas"):
            return next(self.batch([path]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Run directory or model.npz")
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = logging.getLogger("predictions")
    output.propagate = False
    output.addHandler(logging.StreamHandler(sys.stdout))
    failed = False
    try:
        detector = Predictor(args.model, min_score=args.min_score, limit=args.limit)
        for result in detector.batch(args.images, workers=args.workers, preview_dir=args.preview_dir):
            output.info("%s", json.dumps(result, allow_nan=False))
            failed |= "error" in result
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return int(failed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with threadpool_limits(limits=1, user_api="blas"):
        sys.exit(main())
