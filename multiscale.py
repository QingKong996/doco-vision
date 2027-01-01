"""Combine contour proposals with local evidence at several object sizes."""

import cv2
import numpy as np

import context
import templates
from fisher import pool_boxes, read_image
from fitting import RidgeFit, fit_splits
from regions import proposals
from voc import CLASSES, iou, objects
from workers import map_images


def _regions(path, params):
    image = read_image(path)
    h, w = image.shape[:2]
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    boxes = proposals(image)
    overlap = np.zeros(len(boxes))
    examples = []
    for name, box, difficult in objects(path):
        quality = iou(boxes, box)
        overlap = np.maximum(quality, overlap)
        if difficult:
            continue
        label = CLASSES.index(name)
        examples.append((box, label, 1.))
        matches = np.flatnonzero((quality >= .58) & (quality < .9))
        if len(matches):
            examples.append((boxes[rng.choice(matches)], label, .9))
    for i in rng.permutation(np.flatnonzero(overlap < .3))[:5]:
        examples.append((boxes[i], len(CLASSES), 1.))
    if not examples:
        return None
    windows, labels, weights = zip(*examples)
    xy = np.asarray(windows, np.float32) / np.float32([w, h, w, h])
    x = pool_boxes(context.field(image, params), xy).astype(np.float16)
    return x, np.asarray(labels), np.asarray(weights, np.float32), None


def fit(train07, train12, scene, workers):
    params = context.parameters(scene)
    width = params["centers"].shape[0] * (2*params["centers"].shape[1]+1)

    def batches():
        for prefix, paths in (("held_", train12), ("", train07)):
            rows = map_images(_regions, paths, workers, params=params)
            yield prefix, (r for r in rows if r is not None)

    return fit_splits(RidgeFit(width, 1.5), batches(), workers, "dense_")


def score(image, boxes, xy, model, scene):
    integral = context.field(image, context.parameters(model))
    if scene is None:
        scene = context.predict(image, model, integral)
    dense = np.empty((len(boxes), len(CLASSES)), np.float32)
    for start in range(0, len(boxes), 64):
        chunk = slice(start, start+64)
        dense[chunk] = pool_boxes(integral, xy[chunk]) @ model["dense_weights"] + model["dense_bias"]
    return scene, dense, templates.score_regions(image, boxes, model)


def levels(area):
    return np.digitize(area, [.018, .085, .32])


def shortlist(boxes, standard, local, templates, area, center, aspect):
    # A few places at each scale keep high-scoring large boxes from crowding out small objects.
    shape = np.exp(-.19*aspect**2-.28*np.sum(center**2, axis=1)[:, None])
    loose = shape*np.sqrt(np.maximum(.001, local+.05)*np.maximum(.001, templates+.03))
    bins = levels(area)
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    candidates = [[] for _ in CLASSES]

    def propose(idx, scores, limit, overlap):
        if not len(idx):
            return
        rects = xywh[idx].tolist()
        for dst, values in zip(candidates, scores[idx].T):
            values = values.tolist()
            keep = cv2.dnn.NMSBoxes(rects, values, 0., overlap, top_k=48)
            # Suppression of the highest scores cannot depend on lower-ranked boxes.
            if len(keep) < limit and len(idx) > 48:
                keep = cv2.dnn.NMSBoxes(rects, values, 0., overlap)
            dst.extend(idx[i] for i in keep[:limit])

    propose(np.arange(len(boxes)), standard, 5, .4)
    for level, limit in enumerate((2, 3, 3, 2)):
        propose(np.flatnonzero(bins == level), loose, limit, .42)
    rows = []
    for label, ids in enumerate(candidates):
        if not ids:
            continue
        idx = np.unique(ids)
        keep = cv2.dnn.NMSBoxes(xywh[idx].tolist(), standard[idx, label].tolist(), 0., .52)
        rows.extend((label, idx[i], rank) for rank, i in enumerate(keep))
    return np.asarray(rows, dtype=int).reshape(-1, 3).T


def evidence(maps, idx, labels, area, scene, anchors):
    bins = levels(area)
    level = bins[idx]
    cues = [level, idx >= anchors]
    for scores in maps:
        value = scores[idx, labels]
        mean = scores.mean(0)[labels]
        std = scores.std(0)[labels] + .01
        peak = scores.max(0)[labels]
        maxima = np.stack([scores[bins == i].max(0, initial=-1) for i in range(4)])
        best = maxima[level, labels]
        cues.extend([value, value-scores[idx].max(1), value/std, (value-mean)/std, peak,
                     value-peak, best, value-best, (value+.05)*(scene[labels]+.12)])
    a, b = (x[idx, labels] for x in maps[:2])
    return np.column_stack([*cues, a*b, np.abs(a-b)])
