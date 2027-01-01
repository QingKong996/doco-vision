"""Score candidate windows before suppression and predict their center and size errors."""

import logging

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

import adaptive
import calibration
import contours
import context
import detector
import layout
import multiscale
import parts
import templates
from checkpoints import features
from fisher import read_image
from regions import proposals
from voc import CLASSES, image_size, iou, objects


def priors(paths):
    geometry = []
    present = np.zeros(len(CLASSES), np.float32)
    for path in paths:
        seen = set()
        w, h = image_size(path)
        for name, (x, y, r, b), diff in objects(path):
            if diff:
                continue
            label = CLASSES.index(name)
            seen.add(label)
            geometry.append((label, np.log((r-x)/(b-y)), np.log((r-x)*(b-y)/(w*h))))
        if seen:
            present[list(seen)] += 1
    if not geometry:
        raise ValueError("The training split has no non-difficult objects")
    return dict(prior=detector.shape_stats(geometry), bias_context=present/len(paths))


def prescreen(boxes, wh, small, scene, prior, limit=410):
    _, area, center, _, z, size = calibration.geometry(boxes, wh, prior)
    penalty = np.exp(-.16*z*z-.03*size*size-.11*(center**2).sum(1)[:, None])
    local = (small+.036)*penalty
    absolute = local*np.maximum(.04, scene+.12)**.62
    relative = local/(local.max(0)+.06)*np.maximum(.04, scene+.18)**.27
    value = (absolute+.30*relative).max(1)
    groups = np.digitize(area, [.013, .06, .23])
    keep = np.zeros(len(area), bool)
    count = np.diff(np.rint(np.array([0., .17, .40, .68, 1.])*limit).astype(int))
    for group, n in enumerate(count):
        ids = np.flatnonzero(groups == group)
        if len(ids) <= n:
            keep[ids] = True
            continue
        rects = boxes[ids].copy()
        rects[:, 2:] -= rects[:, :2]
        chosen = cv2.dnn.NMSBoxes(rects.tolist(), (value[ids]+1.).tolist(), 0., .68, top_k=int(n*3.5))
        keep[ids[np.asarray(chosen, dtype=int)[:n]]] = True
        if len(chosen) < n:
            rest = ids[~keep[ids]]
            keep[rest[np.argsort(-value[rest], kind="stable")[:n-len(chosen)]]] = True
    return np.flatnonzero(keep)


def shortlist(score, area):
    groups = np.digitize(area, [.014, .058, .23])
    mask = np.zeros(score.shape, bool)
    labels = np.arange(score.shape[1])

    def reserve(idx, limit):
        if len(idx):
            k = min(len(idx), limit)
            ids = np.argpartition(-score[idx], k-1, axis=0)[:k]
            mask[idx[ids], labels] = True

    for i, limit in enumerate((12, 14, 16, 14)):
        reserve(np.flatnonzero(groups == i), limit)
    reserve(np.arange(len(score)), 48)
    cls, idx = mask.T.nonzero()
    return cls, idx, groups


def neighbors(boxes, labels, local, scores):
    blocks = []
    for label in range(len(CLASSES)):
        idx = np.flatnonzero(labels == label)
        if not len(idx):
            continue
        b, a, s = boxes[idx], local[idx], scores[idx]
        extent = b[:, 2:] - b[:, :2]
        area = extent.prod(1)
        overlap = iou(b[:, None], b)
        close = overlap > .46
        strength = close * s[None, :]**2
        mass = strength.sum(1) + 1e-8
        vote = (strength @ b) / mass[:, None]
        delta = (vote-b) / np.tile(extent, 2)
        smaller = area[None, :] < area[:, None]
        higher = s[None, :] > s[:, None]
        far = np.where(overlap < .24, s[None, :], 0.).max(1)
        peak = np.where(close, s[None, :], 0.).max(1)
        count = close.sum(1)
        blocks.append(np.column_stack((
            s, s-peak, s/peak, peak, overlap[:, s.argmax()], count, mass,
            mass/np.maximum(s*s, 1e-7), (overlap*strength).sum(1)/mass,
            higher.sum(1), (higher & close).sum(1), far, s-far, (close*a).sum(1)/count,
            np.where(close & smaller, a, -1.).max(1),
            np.where(close & ~smaller, a, -1.).max(1), delta, iou(b, vote))))
    return np.vstack(blocks)


def boundary_features(field, boxes, ids):
    selected, back = np.unique(ids, return_inverse=True)
    points = np.rint(boxes[selected]/field.factor).astype(np.int32)
    points[:, :2] = np.minimum(points[:, :2], field.wh-1)
    points[:, 2:] = np.maximum(points[:, 2:], points[:, :2]+1)
    return field.features(points)[back]


def descriptors(field, boxes, anchors, wh, model, maps, diff, context, scene):
    spatial = scene[len(CLASSES):]
    scene = scene[:len(CLASSES)]
    if model.get("fast", False):
        local = .35*maps[0] + .65*maps[1]
    elif model.get("compact", False):
        local = .47*maps[0] + .53*maps[1]
    elif "part_weights" in model:
        base, dense, small, scaled, part = maps
        local = .14*base + .15*dense + .17*small + .25*scaled + .29*part
    else:
        base, dense, small, scaled = maps
        local = .20*base + .21*dense + .22*small + .37*scaled
    p, area, center, ratio, z, size = calibration.geometry(boxes, wh, model["prior"])
    bias = np.exp(-.18*z*z-.04*size*size-.28*np.sum(center**2, axis=1)[:, None])
    score = np.maximum(.003, local+.05)*bias
    labels, idx, groups = shortlist(score, area)
    b, pos = boxes[idx], center[idx]
    s, value = score[idx, labels], local[idx, labels]
    best = .27*context + .73*scene
    freq = np.maximum(.01, model["bias_context"][labels])
    c = best[labels]
    mask = labels[:, None] == np.arange(len(CLASSES))
    alt = np.where(mask, -10., best).max(1)
    prior = c/np.sqrt(freq)
    peak = score.max(0)[labels]
    expected = s*np.maximum(.04, c+.12)**.75
    cues = [
        expected, expected/(expected.max()+.005), s, s/peak, c, prior, context[labels], scene[labels],
        c-alt, c-freq, (best > c[:, None]).sum(1), freq, p[idx, labels], bias[idx, labels],
        z[idx, labels], size[idx, labels], model["prior"][labels], area[idx], pos, np.abs(pos),
        np.linalg.norm(pos, axis=1), ratio[idx], idx >= anchors, groups[idx], diff[idx, labels],
        value*prior, value*c, value*c/(freq+.01)]
    for channel in (local, *maps):
        q = channel[idx, labels]
        other = np.where(mask, -2., channel[idx]).max(1)
        mean = channel.mean(0)[labels]
        std = channel.std(0)[labels]+.009
        high = channel.max(0)[labels]
        maxima = np.stack([channel[groups == i].max(0, initial=-1) for i in range(4)])
        lev = maxima[groups[idx], labels]
        cues.extend([q, q*prior, q-other, other, q-high, high, mean, std, (q-mean)/std,
                     (high-q)/std, q*prior/std, lev, q-lev])
    cues.append(neighbors(b, labels, value, s))
    cues.append(boundary_features(field, boxes, idx))
    if len(spatial):
        cues.append(layout.features(b, labels, wh, s, spatial))
    return b, labels, np.column_stack(cues).astype(np.float32)


def candidates(image, model, scene=None, tables=None):
    h, w = image.shape[:2]
    field = contours.ContourField(image)
    raw = proposals(image)
    boxes = np.vstack((raw, contours.proposals(image, field=field)))
    if tables is None:
        tables = {}
    if model.get("fast", False):
        wh = np.array([w, h])
        if scene is None:
            scene = context.predict(image, model)
        small = templates.score_regions(image, boxes, model, tables)
        ids = prescreen(boxes, wh, small, scene[:len(CLASSES)], model["prior"])
        boxes, small = boxes[ids], small[ids]
        grid = templates.grids(image, boxes, tables=tables)
        part = parts.scores(grid, boxes, model)
        return descriptors(field, boxes, (ids < len(raw)).sum(), wh, model, (small, part),
                           np.abs(small-part), scene[:len(CLASSES)], scene)
    a, c, xy, _ = detector.score_regions(image, boxes, model)
    compact = model.get("compact", False)
    if not compact or model.get("mirror", False):
        flipped = boxes.copy()
        flipped[:, [0, 2]] = w - boxes[:, [2, 0]]
        b, d, _, _ = detector.score_regions(cv2.flip(image, 1), flipped, model)
        first, c = (a+b)*.5, (c+d)*.5
    else:
        first = a
    if compact:
        if scene is None:
            scene = context.predict(image, model)
        small = templates.score_regions(image, boxes, model, tables)
        maps = (first, small)
        diff = np.abs(first-small)
    else:
        scene, dense, small = multiscale.score(image, boxes, xy, model, scene, tables)
        maps = [first, dense, small, adaptive.score(image, boxes, model)]
        if "part_weights" in model:
            grid = templates.grids(image, boxes, tables=tables)
            maps.append(parts.scores(grid, boxes, model))
        diff = np.abs(a-b)
    return descriptors(field, boxes, len(raw), np.array([w, h]), model, maps, diff, c, scene)


def targets(boxes, labels, annotations):
    y = np.zeros(len(boxes), np.float32)
    ignore = np.zeros(len(boxes), bool)
    truth = np.zeros_like(boxes)
    for label, box, difficult in annotations:
        overlap = iou(boxes, box)
        same = labels == CLASSES.index(label)
        if difficult:
            ignore |= same & (overlap >= .5)
        else:
            best = same & (overlap > y)
            truth[best] = box
            y[best] = overlap[best]
    return y, ~ignore | (y >= .5), truth


def examples(item, model):
    path, scene = item
    boxes, labels, x = candidates(read_image(path), model, scene)
    y, valid, truth = targets(boxes, labels, objects(path))
    # Sample by image evidence alone so hard negatives keep their natural frequency.
    rng = np.random.default_rng(int(path.stem))
    order = np.argsort(-x[:, 0], kind="stable")
    take = np.r_[order[:90], rng.permutation(order[90:420])[:80], rng.permutation(order[420:])[:70]]
    take = take[valid[take]]
    return x[take], y[take], boxes[take], truth[take]


def center_size(boxes):
    size = boxes[:, 2:]-boxes[:, :2]
    return boxes[:, :2]+.5*size, size


def fit(paths, scene, model, workers, cache=None, cross_fit=False):
    rows = list(features(examples, zip(paths, scene, strict=True), workers, cache, model=model))
    result = {}
    if cross_fit:
        folds = np.empty(len(paths), np.int8)
        for i, (train, held) in enumerate(KFold(2, shuffle=True, random_state=42).split(paths)):
            folds[held] = i
            params = solve([rows[j] for j in train], workers)
            result.update({f"held_fold{i}_" + k: v for k, v in params.items()})
        result["held_folds"] = folds
    result.update(solve(rows, workers))
    return result


def solve(rows, workers):
    x, y, boxes, truth = (np.concatenate(part) for part in zip(*rows))
    hits = y >= .5
    logging.info("Fitting %d candidate scores, %d positive", len(x), hits.sum())
    forest = ExtraTreesRegressor(n_estimators=80, max_depth=23, min_samples_leaf=12,
                                 max_features=.22, random_state=42, n_jobs=workers)
    scores = calibration.pack(forest.fit(x, .7*hits+.3*y))
    keep = y >= .22
    center, size = center_size(boxes[keep])
    c, s = center_size(truth[keep])
    delta = np.column_stack(((c-center)/size, np.log(s/size))).clip(-1., 1.)
    shift = ExtraTreesRegressor(n_estimators=72, max_depth=20, min_samples_leaf=10,
                                max_features=.33, random_state=42, n_jobs=workers)
    shift.fit(x[keep], delta, sample_weight=np.minimum(y[keep], .5)**1.5)
    scores.update({"shift_"+k: v for k, v in calibration.pack(shift).items()})
    return scores


def adjust(boxes, delta, wh):
    center, size = center_size(boxes)
    center += size*(.8*delta[:, :2]).clip(-.5, .5)
    radius = .5*size*np.exp((.8*delta[:, 2:]).clip(-.75, .75))
    left = np.rint(center-radius).clip(0, wh-1)
    right = np.rint(center+radius).clip(left+1, wh)
    return np.hstack((left, right)).astype(int)


def windows(image, model, tables, scene=None, ranker=None, *, rerank=False):
    boxes, labels, x = candidates(image, model, scene, tables)
    if ranker is None:
        ranker = model
    scores = calibration.predict_quality(x, ranker) + .001
    rects = boxes.copy()
    rects[:, 2:] -= rects[:, :2]
    overlap, top, cap = (.335, 620, 100) if rerank else (.37, 280, 75)
    keep = cv2.dnn.NMSBoxesBatched(rects.tolist(), scores.tolist(), labels.tolist(), 0., overlap, top_k=top)
    keep = np.asarray(keep[:cap], dtype=int)
    params = {k[6:]: v for k, v in ranker.items() if k.startswith("shift_")}
    delta = calibration.predict_quality(x[keep], params)
    moved = adjust(boxes[keep], delta, np.asarray(image.shape[1::-1]))
    return moved, labels[keep], scores[keep], boxes[keep], x[keep]


def locate(image, model, tables=None):
    return windows(image, model, tables)[:3]
