import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import detector
from fisher import ImageError, read_image
from voc import CLASSES, iou, objects, subset


def windows(image):
    h, w = image.shape[:2]
    for width, height in ((1, 1), (.8, .8), (.65, .95), (.95, .65),
                          (.55, .55), (.35, .75), (.75, .35), (.32, .32)):
        nx, ny = (1 + int(np.ceil((1-s) * 2 / s)) for s in (width, height))
        for y in np.linspace(0, 1-height, ny):
            for x in np.linspace(0, 1-width, nx):
                left, top = round(x*w), round(y*h)
                right, bottom = round((x+width)*w), round((y+height)*h)
                if left < right and top < bottom:
                    yield left, top, right, bottom


def features(image, boxes):
    hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    gradients, colors = [], []
    for x, y, r, b in boxes:
        patch = cv2.resize(image[y:b, x:r], (32, 32), interpolation=cv2.INTER_AREA)
        gradients.append(hog.compute(patch).ravel())
        colors.append(cv2.resize(patch, (4, 4), interpolation=cv2.INTER_AREA).ravel())
    return np.hstack((normalize(np.array(gradients)), (np.float32(colors)-120)/850))


def samples(path):
    image = cv2.imread(str(path))
    annotations = list(objects(path))
    boxes, labels = [], []
    for name, box, diff in annotations:
        if not diff:
            boxes.append(box)
            labels.append(CLASSES.index(name))
    candidates = np.array(list(windows(image)))
    for _, box, _ in annotations:
        candidates = candidates[iou(candidates, box) < .25]
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    for box in rng.permutation(candidates)[:3]:
        boxes.append(box)
        labels.append(len(CLASSES))
    if boxes:
        return features(image, boxes), labels


def shape_prior(paths):
    ratios = {name: [] for name in CLASSES}
    for path in paths:
        for name, (x, y, r, b), diff in objects(path):
            if not diff:
                ratios[name].append(np.log((r-x)/(b-y)))
    return np.float32([(np.mean(v), max(.35, np.std(v))) if v else (0, 1)
                       for v in ratios.values()])


def fit(paths, pool, baseline):
    rows = [row for row in pool.map(samples, paths) if row]
    x = np.vstack([r[0] for r in rows])
    labels = np.concatenate([r[1] for r in rows])
    y = np.eye(len(CLASSES)+1, dtype=np.float32)[labels, :-1]
    mean = x.mean(0)
    x = normalize(x - mean)
    model = KernelRidge(alpha=.3, kernel="polynomial", degree=3, gamma=1., coef0=.5)
    model.fit(x, y)
    logging.info("training counts by class + background %s", np.bincount(labels))
    params = dict(x=x, mean=mean, weights=model.dual_coef_)
    if not baseline:
        params["prior"] = shape_prior(paths)
    return params


def detect(path, model):
    if "local" in model:
        return detector.detect(path, model)
    image = read_image(path, ignore_orientation=False)
    boxes = list(windows(image))
    if "prior" in model:
        h, w = image.shape[:2]
        for a, b in ((.85, .85), (.65, .65), (.95, .55), (.55, .95), (.45, .45), (.2, .65)):
            x, y = int(w*(1-a)/2), int(h*(1-b)/2)
            boxes.append((x, y, w-x, h-y))
    boxes = np.array(boxes)
    x = normalize(features(image, boxes) - model["mean"])
    scores = (x @ model["x"].T + .5) ** 3 @ model["weights"]
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    if "prior" in model:
        mu, sigma = model["prior"].T
        ratio = np.log(xywh[:, 2] / xywh[:, 3])
        z = (ratio[:, None] - mu) / sigma
        center = (boxes[:, :2] + boxes[:, 2:]) / [w, h] - 1
        scores *= np.exp(-.35*z*z - .8*(center**2).sum(1, keepdims=True))
    rects = xywh.tolist()
    results = []
    for label, values in zip(CLASSES, scores.T):
        for i in cv2.dnn.NMSBoxes(rects, values.tolist(), .02, .35)[:3]:
            results.append({"class": label, "box": boxes[i].tolist(), "score": float(values[i])})
    return sorted(results, key=lambda r: -r["score"])[:20]


def train(args, pool):
    train07 = subset(args.root, 2007, "train", args.train)
    train12 = subset(args.root, 2012, "trainval", args.train)
    paths = train07 + train12
    logging.info("VOC07 train=%d VOC12 trainval=%d", len(train07), len(train12))
    start = perf_counter()
    if args.fisher:
        model = detector.fit(paths, pool, args.workers)
    else:
        model = fit(paths, pool, args.baseline)
    stats = dict(baseline=args.baseline, fisher=args.fisher, train=len(paths),
                 train07=len(train07), train12=len(train12), fit_s=perf_counter()-start)
    return model, stats


def load_model(run):
    run = Path(run)
    with np.load(run / "model.npz" if run.is_dir() else run, allow_pickle=False) as saved:
        return dict(saved)


def _init_worker(model, tolerant):
    global _model, _tolerant
    _model, _tolerant = model, tolerant
    cv2.setNumThreads(1)
    threadpool_limits(limits=1, user_api="blas")


def _predict_one(path, model, tolerant):
    try:
        return detect(path, model)
    except ImageError:
        if tolerant:
            return None
        raise


def _predict(path):
    return _predict_one(path, _model, _tolerant)


def predict_many(paths, model, workers, tolerant=False):
    if workers == 1:
        for path in paths:
            yield _predict_one(path, model, tolerant)
        return
    with mp.Pool(workers, initializer=_init_worker, initargs=(model, tolerant)) as pool:
        yield from pool.imap(_predict, paths, chunksize=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--baseline", action="store_true")
    method.add_argument("--fisher", action="store_true")
    method.add_argument("--image", type=Path, help="Run one image with the saved model")
    method.add_argument("--replay", type=Path, help="Reuse a run's fitted model and VOC07 val split")
    parser.add_argument("--mirror", action="store_true",
                        help="Average Fisher scores on original and horizontally flipped regions")
    parser.add_argument("--limit", type=int, default=20, help="Maximum detections for a single image")
    parser.add_argument("--min-score", type=float, default=0., help="Score cutoff for a single image")
    parser.add_argument("--root", default="data/VOCdevkit")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--full-dev", action="store_true",
                        help="All 2007 train + 2012 trainval, evaluate all 2007 val with Fisher vectors")
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--val", type=int, default=400)
    args = parser.parse_args()
    if min(args.workers, args.train, args.val, args.limit) < 1:
        parser.error("workers, limit and sample counts must be positive")
    if args.full_dev:
        if args.baseline or args.image or args.replay:
            parser.error("--full-dev requires the memory-efficient Fisher detector")
        args.train = args.val = None
        args.fisher = True
    if args.mirror and not (args.fisher or args.replay or args.image):
        parser.error("--mirror needs a Fisher model")
    cv2.setNumThreads(1)
    if args.image:
        model = load_model(args.run)
        if args.mirror:
            if "local" not in model:
                parser.error("--mirror needs a Fisher model")
            model["mirror"] = True
        rows = detect(args.image, model)
        results = [row for row in rows if row["score"] >= args.min_score]
        output = logging.getLogger("predictions")
        output.propagate = False
        output.addHandler(logging.StreamHandler(sys.stdout))
        output.info("%s", json.dumps(results[:args.limit]))
        return
    args.run.mkdir(exist_ok=True, parents=True)
    if args.replay:
        model = load_model(args.replay)
        stats = json.loads((args.replay / "timing.json").read_text())
        args.val = stats["val"]
        stats["reused_from"] = str(args.replay)
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            model, stats = train(args, pool)
    if args.mirror:
        if "local" not in model:
            parser.error("--mirror needs a Fisher model")
        model["mirror"] = True
    stats["mirror"] = bool(model.get("mirror", False))
    val = subset(args.root, 2007, "val", args.val)
    np.savez(args.run / "model.npz", **model)
    logging.info("Scoring %d VOC07 val images", len(val))
    start = perf_counter()
    predictions = {}
    for p, rows in zip(val, predict_many(val, model, args.workers), strict=True):
        predictions[p.stem] = rows
        if len(predictions) % 500 == 0:
            logging.info("Predictions %d/%d", len(predictions), len(val))
    elapsed = perf_counter() - start
    stats.update(workers=args.workers, val=len(val), inference_s=elapsed,
                 ms_per_image=elapsed*1000/len(val))
    for name, data in (("predictions", predictions), ("timing", stats)):
        (args.run / f"{name}.json").write_text(json.dumps(data))
    logging.info("%s", stats)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1, user_api="blas"):
        main()
