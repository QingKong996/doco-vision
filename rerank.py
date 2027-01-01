"""Learn which candidate should represent an object after localization."""

import logging

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import alignment
import localization
import shape
import separation
import verification
from calibration import pack, predict_quality
from checkpoints import features
from fisher import read_image
from detector import discount_nested
from voc import CLASSES, iou, objects


def compare(boxes, labels, scores):
    overlap = iou(boxes[:, None], boxes)
    same = labels[:, None] == labels
    higher = scores[:, None] < scores
    peak = (overlap*same*higher).max(1)
    rival = (overlap*~same*higher).max(1)
    return overlap, same, higher, peak, rival


def shortlist(boxes, labels, scores, limit):
    _, _, _, peak, rival = compare(boxes, labels, scores)
    value = scores*np.exp(-5.5*np.maximum(peak-.16, 0.)**2-.4*rival**2)
    order = np.argsort(-value, kind="stable")
    value = discount_nested(boxes[order], labels[order], value[order], penalty=.42)
    return order[np.argsort(-value, kind="stable")[:limit]]


def suppress(boxes, labels, scores):
    _, _, _, peak, rival = compare(boxes, labels, scores)
    return scores*np.exp(-4.2*np.maximum(peak-.29, 0.)**2-.18*rival**2)


def competition(boxes, labels, scores):
    ov, same, higher, peak, rival = compare(boxes, labels, scores)
    area = (boxes[:, 2:]-boxes[:, :2]).prod(1)
    intersection = ov/(1+ov)*(area[:, None]+area)
    other = (same & ~np.eye(len(scores), dtype=bool))*scores
    s = scores
    values = [s, peak, rival, s*np.exp(-3.2*np.maximum(0., peak-.22)**2),
              (higher & same).sum(1), higher.sum(1), s/s.max(), s/(same*s).max(1),
              other.max(1), s-other.max(1), (other*ov).max(1), ((ov < .2)*other).max(1)]
    for portion in (intersection/area[:, None], intersection/area):
        for mask in (same, ~same):
            covered = portion*mask
            values.extend([(covered*higher).max(1), (covered*(portion < .99999)*s).max(1),
                           ((portion > .5) & mask & higher).sum(1)])
    for cut in (.15, .45, .7):
        strength = ((ov >= cut)*~same*s).max(1)
        values.extend((strength, s-strength, s/(strength+.02)))
    return np.column_stack(values)


def regions(boxes, labels, scores, wh, raw, moved, first, prior, q1, q2, base):
    size = boxes[:, 2:]-boxes[:, :2]
    area = size.prod(1)/np.prod(wh)
    return np.column_stack((
        scores, prior, q1, q2, scores/np.maximum(.001, prior), scores+.25*(q1+q2),
        area, size/wh, size[:, 0]/size[:, 1], (boxes[:, :2]+boxes[:, 2:])/wh-1,
        boxes/np.tile(wh, 2), iou(boxes, raw), iou(boxes, moved), iou(boxes, first),
        iou(raw, moved), iou(first, moved), competition(boxes, labels, scores),
        competition(raw, labels, prior), base[:, :33])).astype(np.float32)


def appearance(values, labels, prior):
    own = values[np.arange(len(labels)), labels]
    alt = np.where(labels[:, None] == np.arange(len(CLASSES)), -np.inf, values).max(1)
    high = values.max(1)
    peak = values.max(0)[labels]
    delta = own-alt
    return np.column_stack((own, alt, delta, own-high, high, own-peak, peak,
                            prior*own, prior*delta, prior*np.maximum(.02, own+.075),
                            prior/(.16+np.abs(delta)), values.mean(1), values.std(1),
                            (values > own[:, None]).sum(1), own-values.mean(1),
                            own/(values.std(1)+.02), np.abs(values).sum(1)))


def evidence(boxes, labels, scores, regions, ids, crops, rate):
    c, s = labels[ids], scores[ids]
    own = crops[np.arange(len(ids)), c]
    margin = own-crops.max(1)
    raw = crops*np.sqrt(np.maximum(rate, .001))
    weight = s*np.exp(np.clip(.46*own+.76*margin-.35, -2., 2.))
    boosted = weight/(1.-s+weight)
    ov, same, _, peak, _ = compare(boxes[ids], c, boosted)
    other = (ov*~same*boosted).max(1)
    extra = np.column_stack((
        boosted, other, peak, boosted-other, boosted/(other+.012), boosted*np.exp(-4.*peak**2),
        (same*boosted).max(1), (ov*same*s).sum(1), (ov*same*s).max(1),
        margin*s, own*s, rate[c], np.arange(len(ids)), appearance(crops, c, s),
        appearance(raw, c, s), appearance(raw+rate, c, s)))
    output = np.zeros((len(labels), extra.shape[1]+1), np.float32)
    output[ids, :-1] = extra
    output[ids, -1] = 1.
    ranking = scores.copy()
    ranking[ids] = boosted
    return np.hstack((output, regions)), ranking


def targets(boxes, labels, scores, annotations):
    overlap = np.zeros(len(labels), np.float32)
    matched = np.full(len(labels), -1)
    ignore = np.zeros(len(labels), bool)
    for j, (name, box, difficult) in enumerate(annotations):
        quality = iou(boxes, box)
        update = (labels == CLASSES.index(name)) & (quality > overlap)
        overlap[update] = quality[update]
        matched[update] = j
        ignore[update] = difficult
    good = overlap >= .5
    unique = np.zeros(len(labels), np.float32)
    for j in np.unique(matched[good]):
        idx = np.flatnonzero(good & (matched == j))
        unique[idx[scores[idx].argmax()]] = 1.
    return np.column_stack((unique, .87*good+.13*overlap, overlap)), ~(ignore & good)


def solve(rows, workers):
    x, y = map(np.concatenate, zip(*rows))
    logging.info("Fitting the final ranking on %d windows and %d distinct hits", len(x), y[:, 0].sum())
    forest = ExtraTreesRegressor(n_estimators=128, max_depth=20, max_features=.26,
                                 min_samples_leaf=9, random_state=42, n_jobs=workers)
    return {"final_"+k: v for k, v in pack(forest.fit(x, y)).items()}


def predict(x, model):
    params = {k[6:]: v for k, v in model.items() if k.startswith("final_")}
    return np.clip(predict_quality(x, params)+.001, .0001, .99999)


def descriptors(image, model, tables, scene=None, ranker=None):
    moved, labels, prior, raw, base = localization.windows(image, model, tables, scene, ranker, rerank=True)
    boxes, scores, first, q1, q2 = alignment.align(image, moved, labels, prior, model, tables)
    wh = np.array(image.shape[1::-1])
    data = regions(boxes, labels, scores, wh, raw, moved, first, prior, q1, q2, base)
    fast = model.get("fast", False)
    ids = shortlist(boxes, labels, scores, 6 if fast else 12)
    params = {k[5:]: v for k, v in model.items() if k.startswith("crop_")}
    scales = verification.SCALES[::2] if fast else verification.SCALES
    crops = verification.classify(image, boxes[ids], params, scales)
    x, ranking = evidence(boxes, labels, scores, data, ids, crops, params["rate"])
    return boxes, labels, x, ranking, moved


def examples(item, model):
    path, scene, fold = item
    ranker = {k[6:]: v for k, v in model.items() if k.startswith(f"fold{fold}_")}
    boxes, labels, x, ranking, _ = descriptors(read_image(path), model, {}, scene, ranker)
    y, valid = targets(boxes, labels, ranking, objects(path))
    return x[valid], y[valid]


def fit(train07, scene, model, workers, cache=None):
    items = zip(train07, scene, model["folds"], strict=True)
    rows = features(examples, items, workers, cache, model=model)
    return solve(rows, workers)


def locate(image, model, tables=None):
    boxes, labels, x, _, moved = descriptors(image, model, tables)
    scores = predict(x, model)[:, 0]
    if any(k.startswith("curve_") for k in model):
        ids = np.argsort(-suppress(boxes, labels, scores), kind="stable")[:16]
        boxes[ids] = shape.correct(image, moved[ids], labels[ids], model, tables)
    values = suppress(boxes, labels, scores)
    if "pair_quality" in model:
        return separation.separate(image, boxes, labels, values, model, tables)
    return boxes, labels, values
