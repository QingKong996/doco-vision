import argparse
from collections import Counter
import json
import logging
from pathlib import Path

import numpy as np

from voc import CLASSES, VALIDATION, image_digest, iou, objects, validation_set


def mistake(annotations, label, box, overlap):
    others = [b for name, b, _ in annotations if name != label]
    other = iou(others, box).max() if others else 0.
    if other >= .5:
        return "wrong_category"
    if overlap >= .1:
        return "localization"
    return "wrong_category" if other >= .1 else "background"


def operating_points(outcomes, positives, thresholds):
    result = []
    for cutoff in thresholds:
        counts = Counter(reason for score, reason in outcomes if score >= cutoff)
        tp = counts.pop("tp", 0)
        fp = sum(counts.values())
        result.append(dict(score=cutoff, tp=tp, fp=fp, precision=tp/max(1, tp+fp),
                           recall=tp/positives if positives else None, fp_types=dict(counts)))
    return result


def evaluate(truth, predictions, thresholds=(.2, .3, .4, .5)):
    if truth.keys() != predictions.keys():
        raise ValueError("Prediction IDs must match the evaluation split, including empty results")
    for key, rows in predictions.items():
        for row in rows:
            x, y, r, b = row["box"]
            if row["class"] not in CLASSES or not (x < r and y < b) or not np.isfinite([x, y, r, b, row["score"]]).all():
                raise ValueError(f"Invalid prediction for {key}: {row}")
    metrics, errors, outcomes = {}, [], []
    for label in CLASSES:
        gt = {key: [(box, diff) for name, box, diff in rows if name == label]
              for key, rows in truth.items()}
        count = sum(not diff for rows in gt.values() for _, diff in rows)
        ranked = [(row["score"], key, row["box"]) for key, rows in predictions.items()
                  for row in rows if row["class"] == label]
        matched, hits = set(), []
        for score, key, box in sorted(ranked, key=lambda row: -row[0]):
            rows = gt[key]
            overlap = 0.
            if rows:
                overlaps = iou([r[0] for r in rows], box)
                idx = int(overlaps.argmax())
                overlap = overlaps[idx]
                if overlap >= 0.5:
                    if rows[idx][1]:
                        continue
                    if (key, idx) not in matched:
                        matched.add((key, idx))
                        outcomes.append((score, "tp"))
                        hits.append(1)
                        continue
            reason = "duplicate" if overlap >= .5 else mistake(truth[key], label, box, overlap)
            outcomes.append((score, reason))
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
                classes=metrics, top10_errors=errors,
                by_score=operating_points(outcomes, sum(m["positives"] for m in metrics.values()), thresholds))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--root", default="data/VOCdevkit")
    parser.add_argument("--val", type=int, help="Number of VOC07 val images for external predictions")
    parser.add_argument("--scores", type=float, nargs="+", default=(.2, .3, .4, .5),
                        help="Report precision, recall and error counts at each cutoff without changing AP")
    args = parser.parse_args()
    if not np.isfinite(args.scores).all():
        parser.error("Score thresholds must be finite")
    predictions = json.loads((args.run / "predictions.json").read_text())
    timing = args.run / "timing.json"
    stats = json.loads(timing.read_text()) if timing.is_file() else {}
    count = args.val if args.val is not None else stats.get("val")
    images = validation_set(args.root, count, stats)
    report = evaluate({p.stem: list(objects(p)) for p in images}, predictions, args.scores)
    report.update(evaluation_split=VALIDATION, val_digest=image_digest(images))
    (args.run / "metrics.json").write_text(json.dumps(report, indent=2))
    logging.info("val=%d mAP=%s classes=%s", len(images), report["mAP"], report["classes"])
    for row in report["by_score"]:
        logging.info("score=%g precision=%.4f recall=%s TP=%d FP=%d %s", row["score"],
                     row["precision"], row["recall"], row["tp"], row["fp"], row["fp_types"])
