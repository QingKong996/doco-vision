"""Rank competing detections using held-out training images."""

import logging

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import alignment
import context
import contours
import detector
import multiscale
import refine
import verification
from checkpoints import features as feature_batches
from fisher import read_image
from regions import proposals
from voc import CLASSES, iou, objects


def edges(image, boxes):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    table = cv2.integral(np.dstack((np.sqrt(gx+gy), image, gx, gy)), sdepth=cv2.CV_64F)

    def region(pad):
        margin = np.rint((boxes[:, 2:] - boxes[:, :2])*pad).astype(int)
        x, y = np.maximum(0, boxes[:, :2]-margin).T
        r, b = np.minimum((w, h), boxes[:, 2:]+margin).T
        return table[b, r]-table[b, x]-table[y, r]+table[y, x], ((r-x)*(b-y))[:, None]

    s1, n1 = region(-.22)
    s2, n2 = region(0.)
    s3, n3 = region(.20)
    core = s1 / np.maximum(n1, 1)
    rim = (s2-s1) / np.maximum(n2-n1, 1)
    outside = (s3-s2) / np.maximum(n3-n2, 1)
    dx, dy = np.sqrt(gx), np.sqrt(gy)
    sx = cv2.integral(cv2.blur(dx-.65*dy, (5, 1)))
    sy = cv2.integral(cv2.blur(dy-.65*dx, (1, 5)))

    def side(t, x, y, b):
        return (t[b, x+1]+t[y, x]-t[y, x+1]-t[b, x]) / (b-y)

    def contrast(a, b):
        return np.linalg.norm(a[:, 1:4]-b[:, 1:4], axis=1)

    x, y, r, b = boxes.T
    sides = np.column_stack((side(sx, x, y, b), side(sx, r-1, y, b),
                             side(sy.T, y, x, r), side(sy.T, b-1, x, r)))
    a, b, c = core[:, 0], rim[:, 0], outside[:, 0]
    return np.column_stack((a, b, c, (a+1)/(b+1), (b+1)/(c+1), (a+1)/(c+1),
                            contrast(core, outside), contrast(core, rim), contrast(rim, outside),
                            (core[:, 4]+1)/(core[:, 5]+1), (rim[:, 4]+1)/(rim[:, 5]+1),
                            sides.mean(1), sides.min(1), sides.max(1), sides.std(1)))


def geometry(boxes, wh, prior):
    width, height = (boxes[:, 2:]-boxes[:, :2]).T
    area, ratio = width*height/np.prod(wh), width/height
    center = (boxes[:, :2]+boxes[:, 2:])/wh - 1
    mu, sigma, mean, spread = prior.T
    z = (np.log(ratio)[:, None]-mu) / sigma
    size = (np.log(area)[:, None]-mean) / spread
    weight = np.exp(-.28*z*z - .16*size*size - .55*(center**2).sum(1, keepdims=True))
    return weight, area, center, ratio, z, size


def shortlist(boxes, scores):
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    rects = xywh.tolist()
    rows = []
    for label, s in enumerate(scores.T):
        keep = cv2.dnn.NMSBoxes(rects, s.tolist(), 0., .4)[:6]
        rows.extend((label, i, rank) for rank, i in enumerate(keep))
    return np.asarray(rows, dtype=int).reshape(-1, 3).T


def competitors(boxes, labels, scores, ranks):
    same = labels[:, None] == labels[None, :]
    overlaps = iou(boxes[:, None], boxes)
    other = (overlaps * ~same * scores).max(1)
    covered = (overlaps * same * (scores[:, None] < scores)).max(1)
    first = (same * scores * (ranks == 0)).max(1)
    return np.column_stack((other, scores-other, scores/(other+.01), covered,
                            scores/np.maximum(1e-5, first), np.full_like(scores, scores.max())))


def candidates(image, model, scene=None):
    h, w = image.shape[:2]
    wh = np.array([w, h])
    boxes = proposals(image)
    rich = "dense_weights" in model
    anchors = len(boxes)
    if rich:
        boxes = np.vstack((boxes, contours.proposals(image)))
    first, ctx, xy, hog = detector.score_regions(image, boxes, model)
    flipped = boxes.copy()
    flipped[:, [0, 2]] = w - boxes[:, [2, 0]]
    second, ctx2, _, _ = detector.score_regions(cv2.flip(image, 1), flipped, model)
    local, context_score = (first+second)*.5, (ctx+ctx2)*.5
    if rich:
        scene, dense, templates = multiscale.score(image, boxes, xy, model, scene)
        base_local = local
        local = .58*local + .42*dense
    elif scene is None:
        scene = context.predict(image, model)
    p, area, center, ratio, z, size = geometry(boxes, wh, model["prior"])
    scores = np.maximum(.001, local+.05) * p * area[:, None]**.075
    if rich:
        labels, idx, ranks = multiscale.shortlist(boxes, scores, local, templates, area, center, z)
    else:
        labels, idx, ranks = shortlist(boxes, scores)
    if not len(labels):
        return np.empty((0, 4), dtype=int), labels, None
    top = scores[idx, labels]
    overlap = iou(boxes[:, None], boxes[idx])
    values = scores[:, labels]
    support = (overlap >= .5) & (values >= .5*top)
    weights = np.where(support, values**2, 0.)
    mass = weights.sum(0)
    votes = np.rint((weights.T @ boxes)/mass[:, None]).astype(int)
    aligned = votes
    if "refine" in model:
        aligned = refine.correct(votes, idx, labels, xy, hog, model["refine"], wh)
    factor = 1 + .1*np.log(mass/top**2)
    freq = np.maximum(.01, model["bias_context"])[labels]
    a, c = local[idx, labels], context_score[labels]
    base = top*np.maximum(.04, c+.12)**.75*factor
    mean, std = local.mean(0)[labels], local.std(0)[labels]+.005
    best = local.max(0)[labels]
    other = local[idx].copy()
    row = np.arange(len(labels))
    other[row, labels] = -10
    mask = labels[:, None] == np.arange(len(CLASSES))
    margin = c - np.where(mask, -10., context_score).max(1)
    distant = np.where(overlap < .25, values, 0.).max(0)
    peak = scores.max(0)[labels]
    evidence = np.column_stack((
        base, top, a, c, np.abs(first-second)[idx, labels], np.abs(ctx-ctx2)[labels],
        a/np.sqrt(freq), c/np.sqrt(freq), mean, std, (a-mean)/std, (best-mean)/std, best, best-a,
        other.max(1), a-other.max(1), np.maximum(other, 0).sum(1), margin,
        np.full(len(idx), context_score.max()), np.full(len(idx), np.maximum(context_score, 0).sum()),
        peak, peak-top, top/peak, distant, top-distant, top/(distant+.01), ranks, factor,
        support.sum(0), (overlap > .5).sum(0), (overlap*weights).sum(0)/mass))

    q, scale, offset, aspect, az, sz = geometry(aligned, wh, model["prior"])
    position = np.column_stack((
        freq, model["prior"][labels], z[idx, labels], np.abs(z[idx, labels]), size[idx, labels],
        area[idx], center[idx], np.linalg.norm(center[idx], axis=1), ratio[idx], p[idx, labels],
        q[row, labels], scale, aspect, az[row, labels], sz[row, labels], np.linalg.norm(offset, axis=1),
        iou(boxes[idx], votes), iou(votes, aligned), iou(boxes[idx], aligned)))

    combined = .35*context_score + .65*scene
    extra, both = scene[labels], combined[labels]
    strength = base * (np.maximum(.04, both+.12)/np.maximum(.04, c+.12))**.75
    global_scores = np.column_stack((
        extra, extra/np.sqrt(freq), both, both-np.where(mask, -10., combined).max(1),
        both/np.sqrt(freq), strength, strength/(.015+strength.max()), extra-c, extra*c,
        both-freq, both*(a+.05), (both[:, None] < combined).sum(1), top*both,
        both/(np.maximum(combined, 0).sum()+.01)))
    comparison = competitors(aligned, labels, base, ranks)
    features = np.hstack((evidence, position, edges(image, aligned), comparison, global_scores))
    if rich:
        maps = (base_local, dense, local, templates)
        extra = multiscale.evidence(maps, idx, labels, area, scene, anchors)
        features = np.hstack((features, extra))
    return aligned, labels, features.astype(np.float32)


def training_rows(item, model):
    path, scene = item
    boxes, labels, x = candidates(read_image(path), model, scene)
    if x is None:
        return None
    quality = np.zeros(len(boxes), np.float32)
    ignore = np.zeros(len(boxes), bool)
    for name, box, difficult in objects(path):
        overlap = iou(boxes, box)
        mask = labels == CLASSES.index(name)
        if difficult:
            ignore |= mask & (overlap >= .5)
        else:
            quality[mask] = np.maximum(quality[mask], overlap[mask])
    valid = ~ignore | (quality >= .5)
    target = .75*(quality >= .5) + .25*quality
    return x[valid], target[valid]


def pack(forest):
    # Flat numeric arrays keep model archives portable without unpickling estimators.
    trees = [e.tree_ for e in forest.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])
    nodes = []
    for offset, tree in zip(roots, trees):
        idx = np.arange(tree.node_count)
        left = np.where(tree.children_left < 0, idx, tree.children_left) + offset
        right = np.where(tree.children_right < 0, idx, tree.children_right) + offset
        nodes.append(np.column_stack((left, right, np.maximum(tree.feature, 0))))
    values = np.concatenate([t.value[:, :, 0] for t in trees]).astype(np.float32)
    if values.shape[1] == 1:
        values = values[:, 0]
    return dict(roots=roots, branches=np.vstack(nodes).astype(np.int32),
                splits=np.concatenate([t.threshold for t in trees]),
                quality=values,
                depth=max(t.max_depth for t in trees))


def predict_quality(x, model):
    left, right, feature = model["branches"].T
    idx = model["roots"][None, :]
    rows = np.arange(len(x))[:, None]
    for _ in range(int(model["depth"])):
        test = x[rows, feature[idx]] <= model["splits"][idx]
        idx = np.where(test, left[idx], right[idx])
    return model["quality"][idx].mean(1, dtype=np.float64)


def fit(paths, scene, model, workers, cache=None):
    items = zip(paths, scene, strict=True)
    rows = feature_batches(training_rows, items, workers, cache, model=model)
    features, targets = zip(*(r for r in rows if r is not None))
    x, y = np.vstack(features), np.concatenate(targets)
    logging.info("Calibrating %d detections from %d held-out training images", len(x), len(paths))
    rich = "dense_weights" in model
    forest = ExtraTreesRegressor(n_estimators=88 if rich else 80, max_depth=20,
                                 min_samples_leaf=16 if rich else 18, max_features=.24 if rich else .33,
                                 random_state=42, n_jobs=workers)
    return pack(forest.fit(x, y))


def detect(path, model, locate=None):
    image = read_image(path)
    h, w = image.shape[:2]
    if ("template_weights" in model or "dense_weights" in model) and max(h, w) > 500:
        # Match VOC resolution before constructing the 27-channel integral image.
        ratio = 500 / max(h, w)
        shape = (max(1, round(w*ratio)), max(1, round(h*ratio)))
        image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
    tables = {}
    if locate is None:
        boxes, labels, x = candidates(image, model)
        if x is None:
            return []
        scores = predict_quality(x, model) + .001
    else:
        boxes, labels, scores = locate(image, model, tables)
        if not len(boxes):
            return []
    if "final_quality" in model or "view_quality" in model:
        order = np.argsort(-scores, kind="stable")[:20]
    else:
        boxes, labels, scores, order = suppress(image, tables, boxes, labels, scores, model)
    if image.shape[:2] != (h, w):
        sy, sx = h/image.shape[0], w/image.shape[1]
        boxes = np.rint(boxes * [sx, sy, sx, sy]).astype(int)
    return [{"class": CLASSES[labels[i]], "box": boxes[i].tolist(), "score": float(scores[i])}
            for i in order]


def suppress(image, tables, boxes, labels, scores, model):
    idx = np.argsort(-scores, kind="stable")
    rects = boxes[idx].copy()
    rects[:, 2:] -= rects[:, :2]
    keep = cv2.dnn.NMSBoxesBatched(rects.tolist(), scores[idx].tolist(), labels[idx].tolist(), 0., .45)
    idx = idx[keep][:50]
    boxes, labels, scores = boxes[idx], labels[idx], scores[idx]
    scores = detector.discount_nested(boxes, labels, scores, penalty=.5)
    different = labels[:, None] != labels[None, :]
    covered = np.triu(iou(boxes[:, None], boxes)*different, k=1).max(0)
    scores *= 1 - .25*covered**2
    order = np.argsort(-scores, kind="stable")[:20]
    if "border_even" in model:
        labels = labels[order]
        boxes, scores = alignment.correct(image, boxes[order], labels, scores[order], model, tables)
        if "crop_weights" in model:
            scores = verification.rescore(image, boxes, labels, scores, model)
        order = np.argsort(-scores, kind="stable")
    return boxes, labels, scores, order
