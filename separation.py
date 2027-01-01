"""Detect a pair of neighboring objects inside a single high-scoring window."""

import logging

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import alignment
import calibration
import parts
import templates
from checkpoints import features
from fisher import read_image
from voc import CLASSES, iou, objects


def divide(boxes, wh):
    size = boxes[:, 2:] - boxes[:, :2]
    center = boxes[:, :2] + size*.5
    shift = np.array([[-.244, 0], [.244, 0], [0, -.244], [0, .244]])
    half = np.array([[.31, .53], [.31, .53], [.53, .31], [.53, .31]])
    lo = np.rint(center[:, None]+(shift-half)*size[:, None]).clip(0, wh-1)
    hi = np.rint(center[:, None]+(shift+half)*size[:, None]).clip(lo+1, wh)
    return np.concatenate([lo, hi], axis=2).astype(int)


def normalize(x):
    return x/np.sqrt(np.einsum("...i,...i->...", x, x)+1.e-5)[..., None]


def repetition(grid):
    grad = grid[:, 1:-1, 1:-1, :27]
    energy = np.linalg.norm(grad, axis=3)
    grad = normalize(grad-grad.mean((1, 2), keepdims=True))
    texture = grid[:, 1:-1, 1:-1, 27:]
    result = []
    for axis in (1, 2):
        m = energy.mean(axis)
        result.extend((m, m[:, 2:6].min(1), m[:, 2:6].mean(1), m.std(1), m.mean(1)))
        contrast = np.linalg.norm(np.diff(texture.mean(axis), axis=1), axis=2)
        result.extend((contrast, contrast.max(1), contrast.mean(1)))
        z = grad if axis == 1 else grad.transpose(0, 2, 1, 3)
        for width in (2, 3, 4, 5):
            similarity = (z[:, :, :-width]*z[:, :, width:]).sum(3)
            result.extend((similarity.mean((1, 2)), similarity.std((1, 2)),
                           similarity.mean(2).max(1), similarity.max(1).mean(1)))
    return np.column_stack(result)


def similarity(grid):
    n = len(grid)
    vectors = normalize(grid.reshape(n, 5, -1))
    first, second = vectors[:, [1, 3]], vectors[:, [2, 4]]
    reverse = grid[:, [2, 4], :, ::-1, :].take(templates.MIRROR, axis=-1)
    mirror = normalize(reverse.reshape(n, 2, -1))
    return np.column_stack((np.einsum("nki,nki->nk", first, second),
                            np.einsum("nki,nki->nk", first, mirror),
                            np.einsum("nki,ni->nk", vectors[:, 1:], vectors[:, 0]),
                            np.einsum("nki,ni->nk", normalize(first+second), vectors[:, 0])))


def describe(image, boxes, labels, model, tables=None):
    wh = np.array(image.shape[1::-1])
    size = boxes[:, 2:]-boxes[:, :2]
    mid = boxes[:, :2]+size*.5
    prior = model["prior"][labels]
    ratio = np.log(size[:, 0]/size[:, 1])
    relative = (ratio-prior[:, 0])/prior[:, 1]
    children = divide(boxes, wh)
    pool = np.concatenate((boxes[:, None], children), axis=1).reshape(-1, 4)
    if tables is None:
        tables = {}
    scale = templates.score_regions(image, pool, model, tables)
    grid = templates.grids(image, pool, tables=tables)
    local = parts.scores(grid, pool, model)
    grid = grid.reshape(len(boxes), 5, 10, 10, 36)
    categories = np.repeat(labels, 5)
    first, q0 = alignment.move(image, pool, categories, model, 1., tables)
    fixed, q1 = alignment.move(image, first, categories, model, .6, tables)
    extent = (fixed[:, 2:]-fixed[:, :2]).reshape(-1, 5, 2)
    fixed = fixed.reshape(-1, 5, 4)
    q0, q1 = q0.reshape(-1, 5), q1.reshape(-1, 5)
    center = (fixed[:, :, 2:]+fixed[:, :, :2])*.5
    norm = extent/size[:, None]
    overlap = iou(fixed[:, 1:], boxes[:, None])
    changed = iou(fixed, pool.reshape(-1, 5, 4))
    rows = [ratio, relative, np.abs(relative), prior, mid/wh, size/wh,
            boxes/np.tile(wh, 2), np.eye(len(CLASSES))[labels],
            repetition(grid[:, 0]), similarity(grid), q0, q1, q1-q0, overlap, changed,
            norm.reshape(len(boxes), -1), ((center-mid[:, None])/size[:, None]).reshape(len(boxes), -1)]
    for scores in (scale, local, (scale+local)*.5):
        chosen = scores[np.arange(len(pool)), categories].reshape(-1, 5)
        best = scores.max(1).reshape(-1, 5)
        rows.extend([chosen, best, chosen-best])
        for a, d in ((1, 2), (3, 4)):
            x, y = chosen[:, a], chosen[:, d]
            u, v = best[:, a], best[:, d]
            rows.extend([x+y, x*y, np.minimum(x, y), np.maximum(x, y), np.abs(x-y),
                         np.minimum(x, y)-chosen[:, 0], x+y-chosen[:, 0], np.minimum(x-u, y-v)])
    for a, d in ((1, 2), (3, 4)):
        left, right = fixed[:, a], fixed[:, d]
        union = np.column_stack((np.minimum(left[:, :2], right[:, :2]), np.maximum(left[:, 2:], right[:, 2:])))
        rows.extend([iou(left, right), iou(union, boxes), iou(union, fixed[:, 0]), q1[:, a]+q1[:, d],
                     np.minimum(q1[:, a], q1[:, d]), np.minimum(q1[:, a], q1[:, d])-q1[:, 0],
                     np.abs(center[:, a]-center[:, d])/size, np.abs(norm[:, a]-norm[:, d])])
    return np.column_stack(rows).astype(np.float32), fixed[:, 1:].reshape(-1, 2, 2, 4), children.reshape(-1, 2, 2, 4)


def union(a, b):
    return np.r_[np.minimum(a[:2], b[:2]), np.maximum(a[2:], b[2:])]


def targets(b, labels, truth, classes):
    size = b[:, 2:]-b[:, :2]
    area = (truth[:, 2:]-truth[:, :2]).prod(1)
    span = np.minimum(b[:, None, 2:], truth[:, 2:])-np.maximum(b[:, None, :2], truth[:, :2])
    ratio = area/size.prod(1)[:, None]
    same = labels[:, None] == classes
    visible = same & (ratio >= .11) & (ratio <= .98) & (span.clip(0).prod(2)/area > .52)
    result = np.zeros((len(b), 6), np.float32)
    quality = (iou(b[:, None], truth)*same).max(1)
    result[:, 0] = quality
    result[:, 1] = quality >= .5
    for i, mask in enumerate(visible):
        boxes = truth[mask]
        for a, one in enumerate(boxes):
            for two in boxes[:a]:
                if iou(one, two) > .36:
                    continue
                support = iou(b[i], union(one, two))
                gap = .5*np.abs((one[2:]+one[:2])-(two[2:]+two[:2]))/size[i]
                if support > max(.46, result[i, 4]) and gap.max() >= .24:
                    result[i, 2:4] = 0.
                    result[i, 2+gap.argmax()] = 1.
                    result[i, 4:] = support, quality[i] < .5
    return result

def examples(path, model):
    items = [(b, CLASSES.index(c)) for c, b, d in objects(path) if not d]
    if not items:
        return
    truth, classes = map(np.array, zip(*items))
    image = read_image(path)
    wh = np.array(image.shape[1::-1])
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    area = (truth[:, 2:]-truth[:, :2]).prod(1)
    samples = [(p, label) for p, label, a in zip(truth, classes, area) if a >= 320 for _ in range(2)]
    for i, j in zip(*np.triu_indices(len(classes), 1)):
        if classes[i] != classes[j] or min(area[i], area[j]) < 280:
            continue
        pair = union(truth[i], truth[j])
        relative = area[[i, j]]/(pair[2:]-pair[:2]).prod()
        if iou(truth[i], truth[j]) <= .44 and relative.min() >= .105 and relative.max() <= .85:
            samples.extend([(pair, classes[i])]*4)
    if not samples:
        return
    order = rng.permutation(len(samples))[:26]
    b, labels = map(np.array, zip(*(samples[i] for i in order)))
    noise = rng.normal(size=(len(b), 4))*rng.uniform(.04, .16, (len(b), 1))
    noise += rng.uniform(-.09, .1, (len(b), 1))*[-1, -1, 1, 1]
    b = np.rint(b+noise*np.tile(b[:, 2:]-b[:, :2], 2)).clip(0, np.tile(wh, 2)).astype(int)
    keep = (b[:, 2:]-b[:, :2] >= 5).all(1)
    if not keep.any():
        return
    b, labels = b[keep], labels[keep]
    x, _, _ = describe(image, b, labels, model)
    return x, targets(b, labels, truth, classes)


def fit(paths, model, workers, cache=None):
    params = {k: v for k, v in model.items() if k.startswith(("prior", "border_", "template_", "part_"))}
    rows = features(examples, paths, workers, cache, model=params)
    data = [r for r in rows if r is not None]
    if not data:
        raise ValueError("No examples for learning adjacent objects")
    x, y = map(np.concatenate, zip(*data))
    logging.info("Separating pairs from %d training windows with %d examples of two objects",
                 len(x), y[:, 2:4].sum())
    forest = ExtraTreesRegressor(n_estimators=80, max_depth=18, max_features=.26,
                                 min_samples_leaf=24, n_jobs=workers, random_state=42)
    return {"pair_"+k: v for k, v in calibration.pack(forest.fit(x, y)).items()}

def expand(boxes, labels, scores, fixed, children, confidence):
    count = len(confidence)
    idx = np.arange(count), confidence[:, 2:4].argmax(1)
    extra = np.rint(.55*fixed[idx]+.45*children[idx]).astype(int)
    probability = confidence[:, 5].clip(0., 1.)
    pair_scores = scores[:count]*probability**.96
    values = scores.copy()
    values[:count] *= 1.-.75*probability
    values = np.r_[values, np.repeat(pair_scores, 2)]
    categories = np.r_[labels, np.repeat(labels[:count], 2)]
    all_boxes = np.vstack((boxes, extra.reshape(-1, 4)))
    # Original detections have already been suppressed against one another.
    ids = np.arange(len(values))
    new = ids >= len(boxes)
    same = categories[:, None] == categories
    higher = (values[:, None] < values) | ((values[:, None] == values) & (ids[:, None] > ids))
    relevant = same & higher & (new[:, None] | new)
    overlap = (iou(all_boxes[:, None], all_boxes)*relevant).max(1)
    values *= np.exp(-8.*np.maximum(0., overlap-.33)**2)
    return all_boxes, categories, values


def separate(image, boxes, labels, scores, model, tables):
    keep = np.argsort(-scores, kind="stable")[:20]
    b, c, s = boxes[keep], labels[keep], scores[keep]
    x, fixed, children = describe(image, b[:6], c[:6], model, tables)
    params = {k[5:]: v for k, v in model.items() if k.startswith("pair_")}
    return expand(b, c, s, fixed, children, calibration.predict_quality(x, params))
