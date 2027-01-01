"""Compare plausible classes for localized detections across overlapping image crops."""

import logging

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import alignment
import calibration
import context
import layout
import localization
import rerank
import verification
from checkpoints import features
from fisher import read_image
from voc import CLASSES, iou, objects


def tiles(w, h, count):
    yield 0, 0, w, h, False
    if count == 1:
        return
    yield 0, 0, w, h, True
    if count == 11:
        width, height = round(.61*w), round(.61*h)
        for x, y in ((0, 0), (1, 0), (0, 1), (1, 1), (.5, .5)):
            a, b = round(x*(w-width)), round(y*(h-height))
            yield a, b, a+width, b+height, False
    for x in (0, round(.38*w)):
        yield x, 0, min(w, x+round(.62*w)), h, False
    for y in (0, round(.38*h)):
        yield 0, y, w, min(h, y+round(.62*h)), False


def project(boxes, frame, wh):
    x, y, r, b, flip = frame
    mapped = boxes + [x, y, x, y]
    if flip:
        mapped[:, [0, 2]] = r - boxes[:, [2, 0]]
    margin = np.column_stack((mapped[:, :2]-[x, y], [r, b]-mapped[:, 2:]))
    margin = margin/np.tile(mapped[:, 2:]-mapped[:, :2], 2)
    # An object truncated by a crop may still be complete at a real image border.
    artificial = np.array([x > 0, y > 0, r < wh[0], b < wh[1]])
    return mapped, np.where(artificial, margin, 1.).min(1)


def collect(image, model, scene, count, tables, ranker=None):
    wh = np.array(image.shape[1::-1])
    rows = []
    base = {k: v for k, v in model.items() if not k.startswith(("crop_", "view_"))}
    for i, frame in enumerate(tiles(*wh, count)):
        x, y, r, b, flip = frame
        crop = image[y:b, x:r]
        if flip:
            crop = cv2.flip(crop, 1)
        cache = {} if i else tables
        windows = localization.windows(crop, base, cache, None if i else scene, ranker)
        boxes, labels, scores, order = calibration.suppress(crop, cache, *windows[:3], base)
        ids = order if i < 2 else order[scores[order] > .018]
        mapped, depth = project(boxes[ids], frame, wh)
        rows.append((mapped, labels[ids], scores[ids], np.full(len(ids), i), depth))
    return tuple(map(np.concatenate, zip(*rows)))


def select(boxes, labels, scores, view, depth, wh, limit):
    overlap = iou(boxes[:, None], boxes)
    same = labels[:, None] == labels
    whole = view < 2
    weight = scores*np.where(whole, 1., np.clip(.4+3.*depth, .25, 1.))
    near = (overlap > .42) & same
    support = np.column_stack([((view == i)*near*weight).max(1) for i in range(11)])
    primary = support[:, :2].mean(1)
    first, second = np.sort(support[:, 2:], axis=1)[:, -2:].T[::-1]
    relative = (boxes[:, 2:]-boxes[:, :2]).prod(1)/np.prod(wh)
    trust = np.where(whole, 1., np.minimum(1., .76+.5*np.sqrt(.02/relative)))
    strength = .46*weight*trust+.28*primary+.18*first+.08*second+.001*scores
    agree = overlap*((overlap > .46) & same)*weight**1.6
    voted = agree@boxes/np.maximum(1.e-9, agree.sum(1)[:, None])
    idx = rerank.shortlist(boxes, labels, strength, limit)
    regions = np.rint(.58*boxes[idx]+.42*voted[idx]).astype(int)
    return regions, idx, strength, voted


def inspect_regions(image, boxes, labels, scores, model, tables):
    aligned, quality, _, q1, q2 = alignment.align(image, boxes, labels, scores, model, tables)
    crops = np.rint(.5*boxes+.5*aligned).astype(int)
    params = {k[5:]: v for k, v in model.items() if k.startswith("crop_")}
    raw = verification.classify(image, crops, params, verification.SCALES[::2])
    return dict(boxes=boxes, aligned=aligned, raw=raw, quality=quality, q1=q1, q2=q2, rate=params["rate"])


def match(boxes, labels, scores, view, depth, wh, idx, strength, voted, regions, scene):
    raw, rate = regions["raw"], regions["rate"]
    n, k = raw.shape
    presence = scene[:k]
    seed = labels[idx]
    fixed = np.rint(.39*regions["boxes"]+.36*regions["aligned"]+.25*voted[idx]).astype(int)
    overlap = iou(fixed[:, None], boxes)
    same = labels == np.arange(k)[:, None]
    whole = view < 2
    confidence = scores*np.where(whole, 1., np.clip(.38+3.15*depth, .3, 1.))

    def evidence(weight):
        return (weight[:, None, :]*same).max(2)

    direct = evidence((overlap > .45)*confidence)
    near = evidence(overlap*scores)
    full = evidence(overlap*scores*whole)
    crop = evidence(overlap*confidence*~whole)
    parent = evidence((overlap > .45)*scores*whole)
    consensus = evidence(overlap*strength)
    support = .32*direct+.21*near+.18*full+.29*consensus
    prior = (.08+presence.clip(0., 1.))**.62
    likelihood = (.05+support)**.66*prior[None, :]**.36*np.maximum(.07, .44+raw)**.76
    alternatives = likelihood.copy()
    alternatives[np.arange(n), seed] = -1.
    second = np.argsort(-alternatives, axis=1, kind="stable")[:, :2]
    cls = np.column_stack((seed, second)).ravel()
    row = np.repeat(np.arange(n), 3)
    rects, original = fixed[row], seed[row]
    source = idx[row]
    score = strength[source]
    size = rects[:, 2:]-rects[:, :2]
    extent, center = size/wh, (rects[:, :2]+.5*size)/wh
    p = presence[cls]
    cues = [score, scores[source], depth[source], view[source], whole[source], row, cls == original,
            extent, extent.prod(1), np.log(size[:, 0]/size[:, 1]), center, np.abs(center-.5),
            rects/np.tile(wh, 2), p, p-presence[original], p-presence.max(), p*confidence[source],
            p/np.sqrt(np.maximum(.001, rate[cls])), rate[cls], np.eye(k)[cls], np.eye(k)[original],
            regions["q1"][row], regions["q2"][row], regions["quality"][row],
            iou(regions["aligned"][row], regions["boxes"][row]),
            iou(rects, boxes[source]), (rects-boxes[source])/np.tile(size, 2)]
    for table in (direct, near, full, crop, parent, consensus, support, raw, likelihood):
        value, best, base = table[row, cls], table[row].max(1), table[row, original]
        cues.extend((value, best, value-best, base, value-base, value*p, value*confidence[source],
                     value*raw[row, cls], value*p*raw[row, cls], (table[row] > value[:, None]).sum(1),
                     value-table.max(0)[cls]))
    for values in (raw, raw*np.sqrt(rate), np.maximum(.04, .13+raw)*prior):
        cues.append(rerank.appearance(values[row], cls, support[row, cls]))
    rank = likelihood[row, cls]
    agree = cls[:, None] == labels
    ov = overlap[row]
    area = (boxes[:, 2:]-boxes[:, :2]).prod(1)
    inter = ov/(1+ov)*(area+size.prod(1)[:, None])
    inside = inter/area
    cover = inter/size.prod(1)[:, None]
    for mask in (whole, ~whole, np.ones(len(boxes), bool)):
        yes, no = mask & agree, mask & ~agree
        cues.extend([(ov*yes).max(1), (ov*yes*scores).max(1), (ov*no*scores).max(1),
                     ((ov > .45)*yes*confidence).sum(1), ((ov > .67)*yes*confidence).max(1),
                     ((ov > .32)*no*confidence).max(1), ((ov < .25)*yes*scores).max(1),
                     (inside*yes*confidence).max(1), (cover*yes*confidence).max(1),
                     (cover*yes*confidence*(inside < .6)).max(1), (inside*yes*confidence*(cover < .6)).max(1),
                     (ov*yes*rank[:, None]).sum(1), (yes & (ov > .34)).sum(1), (yes & (ov > .60)).sum(1)])
    cues.append(layout.features(rects, cls, wh, rank, scene[k:]))
    return np.column_stack(cues).astype(np.float32), rects, cls, rank


def descriptors(image, model, count, tables, ranker=None):
    scene = context.predict(image, model)
    wh = np.array(image.shape[1::-1])
    rows = collect(image, model, scene, count, tables, ranker)
    limit = {1: 12, 6: 16, 11: 18}[count]
    regions, idx, strength, voted = select(*rows, wh, limit)
    crops = inspect_regions(image, regions, rows[1][idx], strength[idx], model, tables)
    return match(*rows, wh, idx, strength, voted, crops, scene)


def targets(boxes, labels, rank, annotations):
    y, valid = rerank.targets(boxes, labels, rank, annotations)
    quality, _, truth = localization.targets(boxes, labels, annotations)
    positive = quality > .22
    source, sizes = localization.center_size(boxes[positive])
    goal, extent = localization.center_size(truth[positive])
    delta = np.zeros((len(boxes), 4))
    delta[positive] = np.column_stack(((goal-source)/sizes, np.log(extent/sizes))).clip(-.9, .9)
    return y, valid, delta


def examples(item, model, count):
    path, fold = item
    ranker = {k[6:]: v for k, v in model.items() if k.startswith(f"fold{fold}_")}
    x, boxes, labels, rank = descriptors(read_image(path), model, count, {}, ranker)
    y, valid, delta = targets(boxes, labels, rank, list(objects(path)))
    return x[valid], y[valid], delta[valid]


def solve(rows, count, workers):
    x, y, delta = map(np.concatenate, zip(*rows))
    logging.info("Checking alternate classes on %d candidates from %d views", len(x), count)
    rank = ExtraTreesRegressor(n_estimators=144, min_samples_leaf=10, max_features=.225,
                               max_depth=22, random_state=42, n_jobs=workers)
    model = {"view_"+k: v for k, v in calibration.pack(rank.fit(x, y)).items()}
    model["views"] = count
    keep = y[:, 2] > .22
    if keep.any():
        shift = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=12, max_features=.24,
                                    max_depth=20, random_state=42, n_jobs=workers)
        shift.fit(x[keep], delta[keep], sample_weight=y[keep, 2])
        model.update({"view_move_"+k: v for k, v in calibration.pack(shift).items()})
    return model


def fit(paths, model, count, workers, cache=None):
    items = zip(paths, model["folds"], strict=True)
    rows = features(examples, items, workers, cache, model=model, count=count)
    return solve(rows, count, workers)


def suppress(boxes, labels, score):
    ids = np.arange(len(score))
    higher = (score[:, None] < score) | ((score[:, None] == score) & (ids[:, None] > ids))
    overlap = iou(boxes[:, None], boxes)*higher
    same = labels[:, None] == labels
    peak = (overlap*same).max(1)
    rival = (overlap*~same).max(1)
    return score*np.exp(-7.5*np.maximum(0., peak-.27)**2-.24*rival**2)


def rank(x, boxes, labels, wh, model):
    params = {k[5:]: v for k, v in model.items() if k.startswith("view_")}
    unique, valid, _ = np.clip(calibration.predict_quality(x, params)+.001, .0001, .99999).T
    if "move_quality" in params:
        motion = {k[5:]: v for k, v in params.items() if k.startswith("move_")}
        moved = localization.adjust(boxes, calibration.predict_quality(x, motion), wh)
        boxes = np.rint(.68*moved+.32*boxes).astype(int)
    return boxes, labels, suppress(boxes, labels, unique**.32*valid**.68)


def locate(image, model, tables):
    x, boxes, labels, _ = descriptors(image, model, int(model["views"]), tables)
    return rank(x, boxes, labels, np.array(image.shape[1::-1]), model)
