import argparse
import json
import logging
from pathlib import Path

import numpy as np

from voc import CLASSES, iou, objects, subset


def evaluate(truth, predictions):
    if truth.keys() != predictions.keys():
        raise ValueError("Prediction IDs must match the evaluation split, including empty results")
    for key, rows in predictions.items():
        for row in rows:
            x, y, r, b = row["box"]
            if row["class"] not in CLASSES or not (x < r and y < b) or not np.isfinite(row["score"]):
                raise ValueError(f"Invalid prediction for {key}: {row}")
    metrics, errors = {}, []
    for label in CLASSES:
        gt = {key: [(box, diff) for name, box, diff in rows if name == label]
              for key, rows in truth.items()}
        count = sum(not diff for rows in gt.values() for _, diff in rows)
        ranked = [(row["score"], key, row["box"]) for key, rows in predictions.items()
                  for row in rows if row["class"] == label]
        matched, hits = set(), []
        for score, key, box in sorted(ranked, key=lambda row: -row[0]):
            rows = gt[key]
            reason = "background"
            if rows:
                overlaps = iou([r[0] for r in rows], box)
                idx = int(overlaps.argmax())
                if overlaps[idx] >= 0.5:
                    if rows[idx][1]:
                        continue
                    if (key, idx) not in matched:
                        matched.add((key, idx))
                        hits.append(1)
                        continue
                    reason = "duplicate"
                else:
                    reason = "localization"
            if len(hits) < 10:
                errors.append(dict(image=key, label=label, score=score, box=box, reason=reason))
            hits.append(0)
        tp = np.cumsum(hits)
        precision = tp / np.arange(1, len(tp) + 1)
        ap = float(np.mean([precision[tp * 10 >= t * count].max(initial=0)
                            for t in range(11)])) if count else None
        metrics[label] = dict(positives=count, tp=len(matched), fp=len(hits)-len(matched), ap=ap)
    aps = [m["ap"] for m in metrics.values() if m["ap"] is not None]
    return dict(images=len(truth), mAP=float(np.mean(aps)) if aps else None,
                classes=metrics, top10_errors=errors)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--root", default="data/VOCdevkit")
    parser.add_argument("--val", type=int, help="Number of VOC07 val images for external predictions")
    args = parser.parse_args()
    predictions = json.loads((args.run / "predictions.json").read_text())
    timing = args.run / "timing.json"
    count = args.val
    if count is None and timing.is_file():
        count = json.loads(timing.read_text())["val"]
    images = subset(args.root, 2007, "val", count)
    report = evaluate({p.stem: list(objects(p)) for p in images}, predictions)
    (args.run / "metrics.json").write_text(json.dumps(report, indent=2))
    logging.info("val=%d mAP=%s classes=%s", len(images), report["mAP"], report["classes"])
