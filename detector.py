"""Region and image-level ridge classifiers for the shared feature pyramid."""

import logging

import cv2
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import refine
from fisher import codebook, describe, pool_boxes, read_image
from regions import proposals
from voc import CLASSES, iou, objects
from workers import map_images


def training_boxes(path, image):
    candidates = proposals(image)
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    overlap = np.zeros(len(candidates))
    boxes, labels, geometry = [], [], []
    jitter = []
    h, w = image.shape[:2]
    for name, box, difficult in objects(path):
        scores = iou(candidates, box)
        overlap = np.maximum(overlap, scores)
        if difficult:
            continue
        label = CLASSES.index(name)
        jitter.extend(refine.targets(candidates, box, scores, label))
        width, height = box[2]-box[0], box[3]-box[1]
        geometry.append((label, np.log(width/height), np.log(width*height/(w*h))))
        boxes.append(box)
        labels.append(label)
        matches = np.flatnonzero(scores >= .6)
        if len(matches):
            boxes.append(candidates[rng.choice(matches)])
            labels.append(label)
    negatives = np.flatnonzero(overlap < .35)
    for idx in rng.permutation(negatives)[:10]:
        boxes.append(candidates[idx])
        labels.append(len(CLASSES))
    return np.asarray(boxes, dtype=np.int32), labels, geometry, jitter


def shape_stats(geometry):
    labels, ratios, areas = np.asarray(geometry).T
    stats = []
    for i in range(len(CLASSES)):
        r, a = ratios[labels == i], areas[labels == i]
        if len(r):
            stats.append((r.mean(), max(.35, r.std()), a.mean(), max(1., a.std())))
        else:
            stats.append((0, 1, -2, 2))
    return np.float32(stats)


def extract(path, model):
    image = read_image(path)
    boxes, labels, geometry, jitter = training_boxes(path, image)
    if not len(boxes):
        return None
    samples = None
    if jitter:
        extra, classes, shifts = zip(*jitter)
        boxes = np.vstack((boxes, extra))
    field, xy, hog, scene = describe(image, boxes, model)
    n = len(labels)
    regions = np.hstack((pool_boxes(field, xy[:n]), hog[:n]))
    if jitter:
        samples = refine.features(xy[n:], hog[n:]), classes, shifts
    return regions, scene, labels, geometry, samples


def fit_classifiers(model, rows, workers):
    categories = np.eye(len(CLASSES)+1, dtype=np.float32)[:, :-1]
    features, scenes, targets, present, geometry, corrections = [], [], [], [], [], []
    for result in rows:
        if result is None:
            continue
        x, scene, labels, positive_boxes, samples = result
        if samples is not None:
            corrections.append(samples)
        features.append(x)
        scenes.append(scene)
        y = categories[labels]
        targets.append(y)
        present.append(y.max(0))
        geometry.extend(positive_boxes)
    rows.clear()
    if not geometry:
        raise ValueError("The training split has no non-difficult objects")
    if corrections:
        with threadpool_limits(limits=workers, user_api="blas"):
            model["refine"] = refine.fit(corrections)
        corrections.clear()
    x = np.vstack(features)
    features.clear()
    scene = np.vstack(scenes)
    scenes.clear()
    logging.info("Fitting on %s regions and %s images", x.shape, scene.shape)
    with threadpool_limits(limits=min(workers, 12), user_api="blas"):
        local = Ridge(alpha=2., solver="cholesky", copy_X=False).fit(x, np.vstack(targets))
        del x
        context = Ridge(alpha=.25, solver="cholesky", copy_X=False)
        context.fit(scene, np.vstack(present))
    model.update(prior=shape_stats(geometry), local=local.coef_.T, intercept=local.intercept_,
                 context=context.coef_.T, bias_context=context.intercept_)
    return model


def fit(paths, workers, held_out=0):
    model = codebook(paths, workers)
    rows = []
    for i, result in enumerate(map_images(extract, paths, workers, model=model), 1):
        rows.append(result)
        if i % 1000 == 0:
            logging.info("Training features %d/%d", i, len(paths))
    partial = fit_classifiers(model.copy(), rows[held_out:], workers) if held_out else None
    return fit_classifiers(model, rows, workers), partial


def region_scores(field, xy, hog, weights):
    # Score the large Fisher component in cache-sized blocks.
    boundary = field.shape[2]
    result = hog @ weights[boundary:]
    for start in range(0, len(xy), 96):
        batch = slice(start, start+96)
        result[batch] += pool_boxes(field, xy[batch]) @ weights[:boundary]
    return result


def discount_nested(boxes, labels, scores, penalty=.55):
    # IoU can be small even when one candidate covers a part of another.
    left = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    right = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    intersection = np.maximum(0, right-left).prod(axis=2)
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    fraction = intersection / np.minimum(areas[:, None], areas[None, :])
    same_class = labels[:, None] == labels[None, :]
    covered = np.triu(fraction * same_class, k=1).max(axis=0)
    return scores * (1 - penalty*covered)


def select(boxes, xywh, scores, xy, hog, model, wh):
    candidates = []
    rects = xywh.tolist()
    for label, values in enumerate(scores.T):
        for i in cv2.dnn.NMSBoxes(rects, values.tolist(), .008, .35)[:4]:
            candidates.append((values[i], label, i))
    if not candidates:
        return []
    candidates.sort(reverse=True)
    best, labels, indices = zip(*candidates[:32])
    best = np.asarray(best)
    values = scores[:, labels]
    overlaps = iou(boxes[:, None, :], boxes[list(indices)])
    support = (overlaps >= .5) & (values >= .5*best)
    weights = np.where(support, values**2, 0)
    votes = weights.sum(axis=0)
    voted = np.rint((weights.T @ boxes) / votes[:, None]).astype(int)
    if "refine" in model:
        voted = refine.correct(voted, list(indices), list(labels), xy, hog, model["refine"], wh)
    adjusted = best * (1 + .1*np.log(votes / best**2))
    order = np.argsort(-adjusted, kind="stable")[:20]
    labels = np.asarray(labels)[order]
    boxes = voted[order]
    # Regression can move previously separate windows onto the same object.
    rects = boxes.copy()
    rects[:, 2:] -= rects[:, :2]
    keep = cv2.dnn.NMSBoxesBatched(rects.tolist(), adjusted[order].tolist(), labels.tolist(), 0., .5)
    boxes, labels = boxes[keep], labels[keep]
    scores = discount_nested(boxes, labels, adjusted[order][keep])
    return [{"class": CLASSES[labels[i]], "box": boxes[i].tolist(), "score": float(scores[i])}
            for i in np.argsort(-scores, kind="stable")]


def score_regions(image, boxes, model):
    field, xy, hog, scene = describe(image, boxes, model)
    local = region_scores(field, xy, hog, model["local"]) + model["intercept"]
    context = scene @ model["context"] + model["bias_context"]
    return local, context, xy, hog


def detect(path, model):
    image = read_image(path)
    h, w = image.shape[:2]
    boxes = proposals(image)
    local, context, xy, hog = score_regions(image, boxes, model)
    if model.get("mirror", False):
        flipped = boxes.copy()
        flipped[:, [0, 2]] = w - boxes[:, [2, 0]]
        alt, scene, _, _ = score_regions(cv2.flip(image, 1), flipped, model)
        local = (local + alt) * .5
        context = (context + scene) * .5
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    mu, sigma, log_size, spread = model["prior"].T
    width, height = xywh[:, 2:3], xywh[:, 3:4]
    z = (np.log(width/height) - mu) / sigma
    area = width*height / (w*h)
    size = (np.log(area) - log_size) / spread
    center = (boxes[:, :2] + boxes[:, 2:]) / [w, h] - 1
    prior = np.exp(-.28*z*z - .16*size*size - .55*(center**2).sum(1, keepdims=True))
    exponent = .075 if model.get("mirror", False) else .18
    scores = (local + .05) * np.maximum(.04, context + .12)**.75 * prior * area**exponent
    return select(boxes, xywh, scores, xy, hog, model, np.array([w, h]))
