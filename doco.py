import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import adaptive
import alignment
import calibration
import context
import detector
import localization
import multiscale
import parts
import rerank
import shape
import separation
import templates
import verification
import views
from checkpoints import checkpoint, fingerprint, load, save, score
from fisher import ImageError, read_image
from voc import CLASSES, FIT_SPLITS, VALIDATION, development_sets, image_digest, iou, objects, validation_set
from workers import map_images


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
    if "view_quality" in model:
        return calibration.detect(path, model, views.locate)
    if "final_quality" in model:
        return calibration.detect(path, model, rerank.locate)
    if "shift_quality" in model:
        return calibration.detect(path, model, localization.locate)
    if "quality" in model:
        return calibration.detect(path, model)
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


def train_ranked(args, train07, train12):
    paths = train07 + train12
    if args.resume:
        options = [args.multiscale, args.localized, args.compact, args.parts, args.fast]
        cache = args.run / ".cache" / fingerprint(paths, options=options)
        cache.mkdir(parents=True, exist_ok=True)

    def stage(name, build):
        return checkpoint(cache / f"{name}.npz", build) if args.resume else build()

    def batches(name):
        return cache / name if args.resume else None

    def baseline():
        if args.fast:
            full, partial = localization.priors(paths), localization.priors(train12)
        else:
            full, partial = detector.fit(paths, args.workers, len(train07))
        return {**full, **{"held_" + k: v for k, v in partial.items()}}

    def spatial():
        vocabulary = stage("vocabulary", lambda: context.codebook(paths, args.workers))
        params, scores = context.fit(paths, len(train07), args.workers, vocabulary,
                                     batches("context"), spatial=args.localized, paired=bool(args.views))
        return dict(params, held_scores=scores)

    model, held = {}, {}

    def merge(params):
        for key, value in params.items():
            if key.startswith("held_"):
                held[key[5:]] = value
            else:
                model[key] = value

    merge(stage("regions", baseline))
    extra = stage("view_context" if args.views else "context", spatial)
    scores = extra.pop("held_scores")
    merge(extra)
    if args.multiscale:
        merge(stage("templates", lambda: templates.fit(train07, train12, args.workers)))
        if not (args.compact or args.fast):
            merge(stage("dense", lambda: multiscale.fit(train07, train12, extra, args.workers,
                                                       batches("dense"))))
            held.update({k: v for k, v in extra.items() if k not in ("scene_weights", "scene_intercept")})
    if args.parts or args.fast:
        def appearance():
            vocab = stage("part_vocab", lambda: parts.codebook(train12, args.workers))
            return parts.fit(train07, train12, vocab, args.workers, batches("parts"))

        merge(stage("parts", appearance))
        held.update({k: v for k, v in model.items() if k.startswith("part_vocab_")})
    if args.fast:
        model["fast"] = held["fast"] = True
    elif args.compact:
        model["compact"] = held["compact"] = True
    elif args.localized:
        def adaptive_regions():
            vocab = stage("scale_vocab", lambda: adaptive.codebook(paths, args.workers))
            return adaptive.fit(train07, train12, vocab, args.workers, batches("adaptive"))

        merge(stage("adaptive", adaptive_regions))
        held.update({k: v for k, v in model.items()
                     if k.startswith("adaptive_") and k not in ("adaptive_weights", "adaptive_intercept")})
    cross_fit = args.rerank or bool(args.views)
    suffix = "_cross" if cross_fit else ""
    if args.localized:
        merge(stage("localize"+suffix, lambda: localization.fit(
            train07, scores, held, args.workers, batches("localize"), cross_fit)))
        merge(stage("alignment"+suffix, lambda: alignment.fit(
            paths, args.workers, batches("alignment"), len(train07) if cross_fit else 0)))
    else:
        model.update(stage("rank", lambda: calibration.fit(train07, scores, held, args.workers, batches("rank"))))
    if args.verify:
        def crops():
            vocab = stage("crop_vocab", lambda: verification.vocabulary(train12, args.workers))
            return verification.fit(train07, train12, vocab, args.workers, batches("crop"), cross_fit)

        merge(stage("verification"+suffix, crops))
    if cross_fit:
        for key, value in model.items():
            if key.startswith("crop_") and key not in ("crop_weights", "crop_mean", "crop_rate"):
                held[key] = value
    if args.views:
        key = f"views_{args.views}"
        model.update(stage(key, lambda: views.fit(train07, held, args.views, args.workers, batches(key))))
    elif args.rerank:
        model.update(stage("final", lambda: rerank.fit(train07, scores, held, args.workers, batches("final"))))
    if args.polish:
        model.update(stage("shape", lambda: shape.fit(paths, model, args.workers, batches("alignment"))))
    if args.separate:
        model.update(stage("pairs", lambda: separation.fit(train12, held, args.workers, batches("pairs"))))
    model.update(mirror=not (args.compact or args.fast), threshold=.3 if args.verify else .2)
    return model


def train(args, train07, train12):
    paths = train07 + train12
    logging.info("VOC07 train=%d VOC12 trainval=%d", len(train07), len(train12))
    start = perf_counter()
    if args.ranked:
        model = train_ranked(args, train07, train12)
    elif args.fisher:
        model, _ = detector.fit(paths, args.workers)
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            model = fit(paths, pool, args.baseline)
    stats = dict(baseline=args.baseline, fisher=args.fisher, resume=args.resume, train=len(paths),
                 train07=len(train07), train12=len(train12), fit_s=perf_counter()-start)
    return model, stats


def load_model(run):
    run = Path(run)
    return load(run / "model.npz" if run.is_dir() else run)


def _predict_one(path, model, tolerant):
    try:
        return detect(path, model)
    except ImageError:
        if tolerant:
            return None
        raise


def predict_many(paths, model, workers, tolerant=False):
    yield from map_images(_predict_one, paths, workers, model=model, tolerant=tolerant)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--baseline", action="store_true")
    method.add_argument("--fisher", action="store_true")
    method.add_argument("--ranked", action="store_true",
                        help="Fit a Fisher detector with spatial context and a learned box ranking")
    method.add_argument("--multiscale", action="store_true",
                        help="Add contour proposals, scale-normalized templates and dense Fisher regions")
    method.add_argument("--localized", action="store_true",
                        help="Use scale-adaptive Fisher vectors and correct centers and sizes before suppression")
    method.add_argument("--fast", action="store_true",
                        help="Screen windows with gradient templates and score selected regions with part statistics")
    method.add_argument("--views", type=int, choices=(1, 6, 11), nargs="?", const=11,
                        help="Compare alternate object categories across whole, mirrored and cropped images")
    method.add_argument("--parts", action="store_true",
                        help="Add an object-aligned vocabulary of local parts to the localized detector")
    method.add_argument("--compact", action="store_true",
                        help="Use scene, Fisher and template evidence for faster localized predictions")
    method.add_argument("--image", type=Path, help="Run one image with the saved model")
    method.add_argument("--replay", type=Path, help="Reuse a run's fitted model and VOC07 val split")
    parser.add_argument("--separate", action="store_true",
                        help="Recheck the leading detections for neighboring objects after box refinement")
    parser.add_argument("--polish", action="store_true",
                        help="Apply a class-specific kernel to refine the most likely detections after ranking")
    parser.add_argument("--rerank", action="store_true",
                        help="Use crop verification and cross-fitted scores to keep one detection per object")
    parser.add_argument("--verify", action="store_true",
                        help="Fit and attach an independent object classifier to recheck the top detections")
    parser.add_argument("--mirror", action="store_true",
                        help="Average Fisher scores on original and horizontally flipped regions")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed fitting stages and validation batches in this run directory")
    parser.add_argument("--limit", type=int, default=20, help="Maximum detections for a single image")
    parser.add_argument("--min-score", type=float, help="Score cutoff for a single image")
    parser.add_argument("--root", default="data/VOCdevkit")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--full-dev", action="store_true",
                        help="All 2007 train + 2012 trainval, evaluate all 2007 val with Fisher vectors")
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--val", type=int, default=400)
    args = parser.parse_args()
    if min(args.workers, args.train, args.val, args.limit) < 1:
        parser.error("workers, limit and sample counts must be positive")
    if args.views:
        if args.rerank or args.polish or args.separate:
            parser.error("--views fits an independent ranking and cannot use --rerank, --polish or --separate")
        if not args.full_dev and args.train < 2:
            parser.error("--views requires at least two VOC07 fitting images")
        args.fast = args.verify = True
    if args.fast and args.mirror:
        parser.error("--fast uses reflection-invariant templates and does not support --mirror")
    if args.fast or args.compact or args.parts:
        args.localized = True
    if args.separate:
        args.polish = True
    if args.polish:
        args.rerank = True
    if args.rerank:
        if not (args.parts or args.fast) or args.train < 2 and not args.full_dev:
            parser.error("--rerank requires --fast or --parts and at least two VOC07 fitting images")
        args.verify = True
    if args.verify and not args.localized:
        parser.error("--verify requires --localized, --compact, --parts or --fast")
    if args.localized:
        args.multiscale = True
    if args.multiscale:
        args.ranked = True
    if args.resume and not (args.ranked or args.replay):
        parser.error("--resume requires --ranked, --multiscale, --compact, --localized, --fast, --parts or --replay")
    if args.ranked:
        args.fisher = True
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
        threshold = model.get("threshold", 0.) if args.min_score is None else args.min_score
        results = [row for row in rows if row["score"] >= threshold]
        output = logging.getLogger("predictions")
        output.propagate = False
        output.addHandler(logging.StreamHandler(sys.stdout))
        output.info("%s", json.dumps(results[:args.limit]))
        return
    args.run.mkdir(exist_ok=True, parents=True)
    if args.replay:
        model = load_model(args.replay)
        stats = json.loads((args.replay / "timing.json").read_text())
        val = validation_set(args.root, stats["val"], stats, model.get("fit_ids", ()))
        stats["reused_from"] = str(args.replay)
    else:
        train07, train12, val = development_sets(args.root, args.train, args.val)
        model, stats = train(args, train07, train12)
        model["fit_ids"] = np.array([p.stem for p in train07 + train12])
        stats.update(fit_splits=FIT_SPLITS, fit_digest=image_digest(train07+train12))
    stats.update(evaluation_split=VALIDATION, val_digest=image_digest(val))
    if args.mirror:
        if "local" not in model:
            parser.error("--mirror needs a Fisher model")
        model["mirror"] = True
    stats["mirror"] = bool(model.get("mirror", False))
    stats["ranked"] = "quality" in model
    stats["multiscale"] = "dense_weights" in model
    stats["localized"] = "shift_quality" in model
    stats["compact"] = bool(model.get("compact", False))
    stats["parts"] = "part_weights" in model
    stats["fast"] = bool(model.get("fast", False))
    stats["verify"] = "crop_weights" in model
    stats["rerank"] = "final_quality" in model
    stats["polish"] = any(k.startswith("curve_") for k in model)
    stats["separate"] = "pair_quality" in model
    stats["views"] = int(model.get("views", 0))
    save(args.run / "model.npz", model)
    logging.info("Scoring %d VOC07 val images", len(val))
    cache = None
    if args.resume:
        key = fingerprint(val, model=args.run / "model.npz")
        cache = args.run / ".cache" / ("validation-" + key)
    predictions, elapsed, resumed = score(val, lambda paths: predict_many(paths, model, args.workers), cache)
    stats.update(workers=args.workers, val=len(val), inference_s=elapsed, reused_predictions=resumed,
                 ms_per_image=elapsed*1000/len(val))
    for name, data in (("predictions", predictions), ("timing", stats)):
        (args.run / f"{name}.json").write_text(json.dumps(data))
    logging.info("%s", stats)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1, user_api="blas"):
        main()
